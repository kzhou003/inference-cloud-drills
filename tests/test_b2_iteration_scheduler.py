import random

from drill import load

m = load("b2_iteration_scheduler")


def state(running=(), waiting=(), blocks=1000, bs=16):
    st = m.State(list(running), list(waiting), m.KVPool(blocks, bs))
    for r in st.running:
        assert st.kv.allocate(r, r.num_computed)
    return st


def decoding(rid, ctx=100):
    return m.Req(rid, num_tokens=ctx + 1, max_new_tokens=50, num_computed=ctx)


def test_running_decodes_get_budget_before_new_prefills():
    st = state([decoding("d1"), decoding("d2")], [m.Req("p", 1000)])
    out = m.schedule(st, token_budget=100, max_num_seqs=8)
    assert list(out.scheduled.items()) == [("d1", 1), ("d2", 1), ("p", 98)]
    assert st.waiting == [] and st.running[-1].req_id == "p"
    assert st.running[-1].num_computed == 98


def test_chunked_prefill_continues_next_step():
    st = state(waiting=[m.Req("p", 250)])
    assert m.schedule(st, 100, 8).scheduled == {"p": 100}
    assert m.schedule(st, 100, 8).scheduled == {"p": 100}
    assert m.schedule(st, 100, 8).scheduled == {"p": 50}
    assert st.running[0].num_computed == 250


def test_long_prefill_threshold_caps_a_chunk_and_lets_others_in():
    st = state(waiting=[m.Req("long", 5000), m.Req("short", 40)])
    out = m.schedule(st, 512, 8, long_prefill_threshold=256)
    assert out.scheduled == {"long": 256, "short": 40}


def test_non_chunked_skips_prompt_that_does_not_fit_and_keeps_its_place():
    st = state(waiting=[m.Req("big", 300), m.Req("small", 50), m.Req("big2", 400)])
    out = m.schedule(st, 100, 8, chunked_prefill=False)
    assert out.scheduled == {"small": 50}
    assert [r.req_id for r in st.waiting] == ["big", "big2"]


def test_max_num_seqs_caps_admission():
    st = state([decoding("d")], [m.Req(f"w{i}", 10) for i in range(5)])
    out = m.schedule(st, 1000, max_num_seqs=3)
    assert list(out.scheduled) == ["d", "w0", "w1"]
    assert len(st.running) == 3 and [r.req_id for r in st.waiting] == ["w2", "w3", "w4"]


def test_budget_is_never_exceeded():
    st = state([decoding(f"d{i}") for i in range(10)], [m.Req("p", 999)])
    out = m.schedule(st, 5, 64)
    assert sum(out.scheduled.values()) == 5 and list(out.scheduled) == ["d0", "d1", "d2", "d3", "d4"]


def test_kv_shortage_preempts_newest_running_and_blocks_waiting():
    # block_size 16: each running request holds exactly 1 full block (16 computed of 17 tokens)
    a = m.Req("a", 17, 10, num_computed=16)
    b = m.Req("b", 17, 10, num_computed=16)
    c = m.Req("c", 17, 10, num_computed=16)
    st = state([a, b, c], [m.Req("new", 8)], blocks=4, bs=16)
    # a and b need a 2nd block each; only 1 free block → b's allocation preempts c
    out = m.schedule(st, 100, 8)
    assert out.preempted == ["c"]
    assert out.scheduled == {"a": 1, "b": 1}
    assert [r.req_id for r in st.waiting] == ["c", "new"]
    assert c.num_computed == 0 and c.num_preemptions == 1
    assert st.kv.free_blocks == 0


def test_self_preemption_stops_the_running_pass():
    a = m.Req("a", 33, 10, num_computed=16)     # wants 17 more tokens → 3 blocks total
    st = state([a], [], blocks=2, bs=16)
    out = m.schedule(st, 100, 8)
    assert out.preempted == ["a"] and out.scheduled == {}
    assert st.running == [] and st.waiting == [a] and st.kv.free_blocks == 2


def test_waiting_head_of_line_stops_without_preemption():
    st = state([decoding("d", ctx=15)], [m.Req("huge", 200), m.Req("tiny", 5)], blocks=5, bs=16)
    out = m.schedule(st, 1000, 8)
    assert out.scheduled == {"d": 1}
    assert out.preempted == [] and [r.req_id for r in st.waiting] == ["huge", "tiny"]


def test_invariants_over_a_long_random_simulation():
    rng = random.Random(3)
    st = state(blocks=60, bs=16)
    done, arrived = set(), 0
    for step in range(3000):
        if rng.random() < 0.3 and arrived < 200:
            st.waiting.append(m.Req(f"r{arrived}", rng.randint(5, 300), rng.randint(1, 60)))
            arrived += 1
        out = m.schedule(st, rng.choice([64, 128, 512]), 8, long_prefill_threshold=rng.choice([0, 96]),
                         chunked_prefill=True)
        assert sum(out.scheduled.values()) <= 512
        assert len(st.running) <= 8
        assert sum(st.kv.held.values()) <= 60
        for r in st.running:
            assert r.num_computed <= r.num_tokens
        done.update(m.advance(st, out))
    assert len(done) == arrived == 200
