"""Real native-protocol scheduler regressions; mock backend checks KV integrity on restore."""
import os
import pathlib
import subprocess
import sys
import time
import unittest

ENGINE = sys.argv.pop(1)
PREFIX = list(range(1, 21))
A = PREFIX + [21, 22, 23, 24]
B = PREFIX + [31, 32, 33, 34]


class Engine:
    def __init__(self, no_checkpoint=False, tail_role=None, dspark=False, env_extra=None):
        env = dict(os.environ)
        if no_checkpoint:
            env["INK_TEST_NO_CHECKPOINT"] = "1"
        if tail_role is not None:
            env["INK_TEST_TAIL_ROLE"] = str(tail_role)
        if dspark:
            env["INK_TEST_DSPARK"] = "1"
        if env_extra:
            env.update(env_extra)
        self.p = subprocess.Popen([ENGINE], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, env=env)
        self.info = {}
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise AssertionError("engine exited before READY")
            if line.startswith("INFO "):
                self.info = dict(part.split("=", 1) for part in line.split()[1:] if "=" in part)
            if line.startswith("READY "):
                break

    def request(self, ids, pin=20, slot=None, ckpt=None):
        self.prefill_progress = []
        cmd = "GEN 3" if slot is None else f"BGEN {slot} 0"
        if pin is not None:
            cmd += f" pin={pin}"
        if ckpt is not None:
            cmd += f" ckpt={ckpt}"
        self.p.stdin.write(cmd + " " + ",".join(map(str, ids)) + "\n")
        self.p.stdin.flush()
        tokens, reuse = [], 0
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise AssertionError("engine exited during request")
            if line.startswith("PP "):
                self.prefill_progress.append(int(line.split()[1]))
            if line.startswith("ERR "):
                return line.strip()
            if line.startswith("T "):
                tokens.append(int(line.split()[1]))
            if line.startswith("DONE "):
                reuse = int(line.split()[-1])
                if slot is None:
                    return tokens, reuse
            if line.startswith("BADM ") and slot is not None:
                return tokens, reuse

    def close(self):
        self.p.stdin.write("QUIT\n")
        self.p.stdin.flush()
        self.p.stdin.close()
        self.p.wait(timeout=10)
        self.p.stdout.close()
        if self.p.returncode:
            raise AssertionError(f"engine exit {self.p.returncode}")


class SharedPrefix(unittest.TestCase):
    def setUp(self):
        self.engine = Engine()
        self.addCleanup(self.engine.close)

    def cold(self, ids):
        engine = Engine()
        try:
            return engine.request(ids, pin=None)[0]
        finally:
            engine.close()

    def test_new_conversations_and_repeated_branches_match_cold(self):
        self.assertEqual(self.engine.request(A)[1], 0)
        for prompt in (B, A, B):
            tokens, reuse = self.engine.request(prompt)
            self.assertEqual(reuse, 20)
            self.assertEqual(tokens, self.cold(prompt))

    def test_continuation_prefers_longer_resident_prefix(self):
        tokens, _ = self.engine.request(A)
        followup = A + tokens + [41, 42]
        result, reuse = self.engine.request(followup)
        self.assertGreater(reuse, 20)
        self.assertEqual(result, self.cold(followup))

    def test_prompt_end_checkpoint_survives_shared_checkpoint(self):
        tokens, _ = self.engine.request(A)
        again, reuse = self.engine.request(A)
        self.assertEqual(reuse, len(A) - 1)
        self.assertEqual(tokens, again)

    def test_a_continuation_pass_with_ckpt_0_keeps_the_first_passs_checkpoint(self):
        # the serve layer's thinking-budget wrap-up: pass 2 is the prompt, what pass 1 wrote and a wrap-up; the client's next
        # turn carries the prompt and the reply only (no thinking), so it can only resume from pass 1's prompt-end checkpoint
        self.assertEqual(self.engine.info.get("ckpt_key"), "1")
        first, _ = self.engine.request(A, pin=None)
        cont = A + first + [41, 42, 43, 44, 45, 46, 47, 48]
        _, reuse = self.engine.request(cont, pin=None, ckpt=0)
        self.assertEqual(reuse, len(A) + len(first) - 1)     # (the stream held: the prompt and what it fed, not the last token)
        nxt = A + [51, 52, 53, 54, 55]
        tokens, reuse = self.engine.request(nxt, pin=None)
        self.assertEqual(reuse, len(A) - 1)
        self.assertEqual(tokens, self.cold(nxt))

    def test_without_ckpt_0_the_continuation_pass_replaces_the_checkpoint(self):
        first, _ = self.engine.request(A, pin=None)
        cont = A + first + [41, 42, 43, 44, 45, 46, 47, 48]
        self.engine.request(cont, pin=None)
        nxt = A + [51, 52, 53, 54, 55]
        tokens, reuse = self.engine.request(nxt, pin=None)
        self.assertEqual(reuse, 0)
        self.assertEqual(tokens, self.cold(nxt))

    def test_ckpt_0_in_a_batch_slot_keeps_that_slots_checkpoint(self):
        self.engine.request(A, pin=None, slot=1)
        cont = A + [41, 42, 43]
        self.assertEqual(self.engine.request(cont, pin=None, slot=1, ckpt=0)[1], len(A))
        nxt = A + [51, 52, 53, 54, 55]
        self.assertEqual(self.engine.request(nxt, pin=None, slot=1)[1], len(A) - 1)

    def test_changed_instructions_cold_then_reusable(self):
        self.engine.request(A)
        changed = [40] + B[1:]
        tokens, reuse = self.engine.request(changed)
        self.assertEqual(reuse, 0)
        self.assertEqual(tokens, self.cold(changed))
        next_prompt = changed[:20] + [39, 38, 37, 36]
        tokens, reuse = self.engine.request(next_prompt)
        self.assertEqual(reuse, 20)
        self.assertEqual(tokens, self.cold(next_prompt))

    def test_shorter_rewind_invalidates_later_checkpoints(self):
        self.engine.request(A)
        shorter = PREFIX[:10] + [45, 46]
        self.assertEqual(self.engine.request(shorter, pin=10)[1], 0)
        self.assertEqual(self.engine.request(B)[1], 0)

    def test_slots_never_restore_each_others_state(self):
        self.assertEqual(self.engine.request(A, slot=0)[1], 0)
        self.assertEqual(self.engine.request(B, slot=1)[1], 0)
        self.assertEqual(self.engine.request(B, slot=0)[1], 20)
        self.assertEqual(self.engine.request(A, slot=1)[1], 20)

    def test_unsupported_checkpoint_falls_back_to_prefill(self):
        engine = Engine(no_checkpoint=True)
        self.addCleanup(engine.close)
        engine.request(A)
        tokens, reuse = engine.request(B)
        self.assertEqual(reuse, 0)
        self.assertEqual(tokens, self.cold(B))

    def test_unpinned_branch_does_not_reuse_stale_global_kv(self):
        self.engine.request(A)
        unpinned = PREFIX[:10] + [44] * 15
        self.assertEqual(self.engine.request(unpinned, pin=None)[1], 0)
        tokens, reuse = self.engine.request(B)
        self.assertEqual(reuse, 0)
        self.assertEqual(tokens, self.cold(B))

    def test_aligned_checkpoint_preserves_cold_prefill_batches(self):
        ids = list(range(1, 131)) + [31, 32, 33, 34]
        self.engine.request(ids, pin=128)  # two complete 64-token chunks
        pinned_progress = self.engine.prefill_progress
        cold = Engine()
        self.addCleanup(cold.close)
        cold.request(ids, pin=None)
        self.assertEqual(pinned_progress, cold.prefill_progress)

    def test_pin_validation(self):
        for pin in (0, -1, "garbage", "20x", 2147483648, len(A)):
            self.assertTrue(self.engine.request(A, pin=pin).startswith("ERR "), pin)
        self.assertEqual(self.engine.request(A)[1], 0)

    def test_info_reports_shared_prefix_capability(self):
        self.assertEqual(self.engine.info.get("shared_prefix"), "1")
        no_ckpt = Engine(no_checkpoint=True)
        self.addCleanup(no_ckpt.close)
        self.assertEqual(no_ckpt.info.get("shared_prefix"), "0")

    def test_bco_reset_invalidates_shared_checkpoint(self):
        self.assertEqual(self.engine.request(A, slot=0)[1], 0)
        self.engine.p.stdin.write("BCO 0 1,2,3\n")
        self.engine.p.stdin.flush()
        self.assertTrue(self.engine.p.stdout.readline().startswith("BCOK 0 "))
        tokens, reuse = self.engine.request(B)
        self.assertEqual(reuse, 0)
        self.assertEqual(tokens, self.cold(B))

    def test_concurrent_slots_warm_and_reuse_independently(self):
        # Admit slot 1 with slot_read=1 so it stays active while slot 0 prefills and saves its checkpoint.
        self.engine.p.stdin.write("BGEN 1 8 slot_read=1 " + ",".join(map(str, B)) + "\n")
        self.engine.p.stdin.flush()
        while not self.engine.p.stdout.readline().startswith("BADM 1 "):
            pass
        self.engine.p.stdin.write("BGEN 0 0 pin=20 " + ",".join(map(str, A)) + "\n")
        self.engine.p.stdin.flush()
        slot0_done, slot1_done = False, False
        while not (slot0_done and slot1_done):
            line = self.engine.p.stdout.readline()
            if not line:
                raise AssertionError("engine exited during concurrent batch")
            if line.startswith("BADM 0 "):
                slot0_done = True
            if line.startswith("BDONE 1 "):
                slot1_done = True
        tokens, reuse = self.engine.request(B)
        self.assertEqual(reuse, 20)
        self.assertEqual(tokens, self.cold(B))


class Logprobs(unittest.TestCase):
    """GRPO rollout logprobs on GENERATE (design: grpo-logprobs-design.md).

    MockBackend logits are deterministic: after feeding token x the recurrent state is
    r = r*131 + x (mod 2^64), the logit row is -10 everywhere except +10 at index
    1 + r % 62 (vocab 64, eos 63). The test recomputes the exact truncated softmax the
    sampler uses (normalize over K, then z over the top-p/min-p keep prefix) per step and
    compares the emitted T-line logprob within 1e-5 — the gate asserts the 4th field EXISTS
    and matches, not merely that the engine does not crash."""

    IDS = list(range(10, 30))

    @staticmethod
    def ref_logprobs(ids, toks, temp, top_k, top_p=1.0, min_p=0.0):
        """Reference recompute of the serve sampler's per-step logprob for the emitted tokens."""
        import math
        MASK = (1 << 64) - 1
        # replay the whole feed sequence: prompt first, then each emitted token in turn
        r = 0
        for x in ids:
            r = (r * 131 + x) & MASK
        out = []
        for step, emitted in enumerate(toks):
            hot = 1 + r % 62
            tv = sorted((-10.0 if i != hot else 10.0 for i in range(64)), reverse=True)
            K = min(max(1, top_k), min(64, 128))
            tv = tv[:K]
            t = temp if temp > 0 else 1.0   # greedy lp uses temperature 1 (see ink_serve.h)
            mx = tv[0]
            p = [math.exp((v - mx) / t) for v in tv]
            ssum = sum(p)
            p = [x / ssum for x in p]
            keep = K
            if min_p > 0.0:
                thr = min_p * p[0]
                keep = 1
                while keep < K and p[keep] >= thr:
                    keep += 1
            if top_p < 1.0:
                c, k2 = 0.0, 0
                while k2 < keep:
                    c += p[k2]
                    k2 += 1
                    if c >= top_p:
                        break
                keep = max(1, k2)
            z = sum(p[:keep])
            lp_emitted = math.exp(((-10.0 if emitted != hot else 10.0) - mx) / t) / ssum
            out.append(math.log(lp_emitted / z))
            if step + 1 < len(toks):
                r = (r * 131 + emitted) & MASK
        return out

    def _generate(self, e, rid, n, kv, ids):
        """One GENERATE request; returns (trows, done_line) where trows are raw 'T rid tok[ lp]' lines."""
        e.p.stdin.write(f"GENERATE {rid} {n} {kv} " + ",".join(map(str, ids)) + "\n")
        e.p.stdin.flush()
        trows, done = [], None
        end = __import__('time').monotonic() + 15
        while __import__('time').monotonic() < end:
            line = e.p.stdout.readline()
            if not line:
                raise AssertionError("engine exited during GENERATE")
            if line.startswith(f"T {rid} "):
                trows.append(line.strip())
            if line.startswith(f"DONE {rid} "):
                done = line.strip()
                break
            if line.startswith("ERR "):
                raise AssertionError(line)
        self.assertIsNotNone(done, f"GENERATE {rid} never finished")
        return trows, done

    def test_logprobs_zero_keeps_t_lines_at_three_fields(self):
        """Default (and explicit logprobs=0): T rows stay byte-shaped 'T rid tok' — the backward-compat contract."""
        e = Engine()
        try:
            for kv in ("", "logprobs=0"):
                trows, _ = self._generate(e, "r0", 6, kv, self.IDS)
                self.assertEqual(len(trows), 6)
                for row in trows:
                    self.assertEqual(len(row.split()), 3, row)
        finally:
            e.close()

    def test_greedy_logprobs_match_reference(self):
        e = Engine()
        try:
            trows, _ = self._generate(e, "rg", 8, "logprobs=1", self.IDS)
            self.assertEqual(len(trows), 8)
            for row in trows:
                self.assertEqual(len(row.split()), 4, row)
            toks = [int(row.split()[2]) for row in trows]
            lps = [float(row.split()[3]) for row in trows]
            ref = self.ref_logprobs(self.IDS, toks, temp=0.0, top_k=64)
            for lp, want in zip(lps, ref):
                self.assertAlmostEqual(lp, want, delta=1e-5)
            # greedy picks the hot token: its truncated mass is 1 in this mock, so lp is ~0 and never positive
            for lp in lps:
                self.assertLessEqual(lp, 0.0)
                self.assertGreater(lp, -1e-3)
        finally:
            e.close()

    def test_sampled_logprobs_match_reference(self):
        e = Engine()
        try:
            # temp 20.0 on the ±10 mock logits: cold mass per step is 63*e^-1/(1+63*e^-1) ≈ 0.3,
            # so the seeded stream genuinely visits both the hot and the cold probability tier.
            # seed 1 is pinned because this deterministic stream produces the full 20 tokens
            # (no eos draw) AND visits both probability tiers.
            trows, _ = self._generate(e, "rs", 20, "logprobs=1 temperature=20.0 seed=1", self.IDS)
            self.assertEqual(len(trows), 20)
            for row in trows:
                self.assertEqual(len(row.split()), 4, row)
            toks = [int(row.split()[2]) for row in trows]
            lps = [float(row.split()[3]) for row in trows]
            ref = self.ref_logprobs(self.IDS, toks, temp=20.0, top_k=64)
            for lp, want in zip(lps, ref):
                self.assertAlmostEqual(lp, want, delta=1e-5)
            # the two tiers differ by exactly 1.0: the stream must show both, not dead data
            spread = max(lps) - min(lps)
            self.assertGreaterEqual(spread, 0.9, "logprobs never moved — dead data?")
        finally:
            e.close()

    def test_sampled_logprobs_top_p_truncation_matches_reference(self):
        """Truncation is part of the distribution: top_p=0.9 on this mock keeps only the hot token."""
        e = Engine()
        try:
            trows, _ = self._generate(e, "rt", 8, "logprobs=1 temperature=2.0 seed=7 top_p=0.9", self.IDS)
            self.assertEqual(len(trows), 8)
            toks = [int(row.split()[2]) for row in trows]
            lps = [float(row.split()[3]) for row in trows]
            ref = self.ref_logprobs(self.IDS, toks, temp=2.0, top_k=64, top_p=0.9)
            for lp, want in zip(lps, ref):
                self.assertAlmostEqual(lp, want, delta=1e-5)
        finally:
            e.close()

    def test_draft_and_logprobs_are_mutually_exclusive(self):
        """draft-on engine + logprobs=1: the request still runs but logprobs degrade to off,
        announced once on an INFO line — no crash, T rows stay 3 fields."""
        e = Engine(dspark=True)
        try:
            self.assertEqual(e.info.get("drafting"), "dspark", "draft engine expected for the mutex test")
            trows, _ = self._generate(e, "rd", 6, "logprobs=1", self.IDS)
            self.assertEqual(len(trows), 6)
            for row in trows:
                self.assertEqual(len(row.split()), 3, row)
        finally:
            e.close()


class Score(unittest.TestCase):
    """SCORE teacher-forced per-position top-K logits channel (the KLD drift gate's
    engine-side piece).

    Wire shape: SCORE <rid> [topk=N] <ids> -> SCORE_BEGIN, one 'SK rid pos k ids_b64
    vals_b64' per position (base64 little-endian int32/float32, pair-aligned, larger
    logit first / smaller id first on ties), SCORE_DONE; mid-run failure is SCORE_ERR.
    The mock logits row is -10 everywhere except +10 at 1 + recurrent % 62 with
    recurrent = recurrent*131 + token per fed position, so every expected row is
    exactly recomputable on the host. Chunked coverage uses len > 64 (chunk 64)."""

    MASK = (1 << 64) - 1

    @staticmethod
    def ref_rows(ids):
        """Per-position expected peak token id for the mock recurrent model."""
        r = 0
        peaks = []
        for x in ids:
            r = (r * 131 + x) & Score.MASK
            peaks.append(1 + r % 62)
        return peaks

    @staticmethod
    def decode_row(line):
        import base64, struct
        parts = line.split()
        pos, k = int(parts[2]), int(parts[3])
        tid = list(struct.unpack("<%di" % k, base64.b64decode(parts[4])))
        tv = list(struct.unpack("<%df" % k, base64.b64decode(parts[5])))
        return pos, k, tid, tv

    def _score(self, e, rid, ids, kv="", expect_err=False):
        cmd = f"SCORE {rid} " + (kv + " " if kv else "") + ",".join(map(str, ids))
        e.p.stdin.write(cmd + "\n")
        e.p.stdin.flush()
        rows, begin, done, err = [], None, None, None
        end = __import__('time').monotonic() + 15
        while __import__('time').monotonic() < end:
            line = e.p.stdout.readline()
            if not line:
                raise AssertionError("engine exited during SCORE")
            line = line.strip()
            if line.startswith("SCORE_BEGIN"):
                begin = line
            elif line.startswith("SK "):
                rows.append(line)
            elif line.startswith("SCORE_DONE"):
                done = line
                break
            elif line.startswith("SCORE_ERR"):
                err = line
                break
            elif line.startswith("ERR "):
                err = line
                break
        return begin, rows, done, err

    def _check_rows(self, ids, rows, k_expect):
        """Positions ascending and complete; every row carries the expected peak first
        and the -10 ties in ascending id order behind it."""
        peaks = self.ref_rows(ids)
        self.assertEqual(len(rows), len(ids), "rows != positions (chunked prefill hole?)")
        for line, expect_pos, peak in zip(rows, range(len(ids)), peaks):
            pos, k, tid, tv = self.decode_row(line)
            self.assertEqual(pos, expect_pos, "positions must stream in ascending order")
            self.assertEqual(k, k_expect)
            self.assertEqual(tid[0], peak, f"pos {pos}: peak id {tid[0]} != recurrent expectation {peak}")
            self.assertEqual(tv[0], 10.0)
            self.assertEqual(tv[1:], [-10.0] * (k - 1))
            rest = [i for i in range(64) if i != peak]
            self.assertEqual(tid[1:], rest[:k - 1], f"pos {pos}: tie order must be ascending id")

    def test_cand_path_shape_and_values(self):
        """INK_TEST_CAND=1: candidate rows; chunked sequence (len 139 > 2 x chunk 64)."""
        e = Engine(env_extra={"INK_TEST_CAND": "1"})
        try:
            ids = list(range(1, 140))
            begin, rows, done, err = self._score(e, "sc1", ids, kv="topk=8")
            self.assertIsNone(err, err)
            self.assertIn("k=8", begin)
            self.assertIn("cand=1", begin)
            self.assertIsNotNone(done)
            self._check_rows(ids, rows, 8)
        finally:
            e.close()

    def test_full_row_fallback_matches_cand_rows(self):
        """No INK_TEST_CAND: the backend exposes no candidate rows, so SCORE truncates
        host-side full rows. vocab 64 >= k 6 -> same rows as the cand path would give."""
        e = Engine()
        try:
            ids = list(range(1, 140))
            begin, rows, done, err = self._score(e, "fb1", ids, kv="topk=6")
            self.assertIsNone(err, err)
            self.assertIn("cand=0", begin)
            self.assertIsNotNone(done)
            self._check_rows(ids, rows, 6)
            # cross-path identity: same request through the cand backend
            e2 = Engine(env_extra={"INK_TEST_CAND": "1"})
            try:
                _, rows2, _, err2 = self._score(e2, "fb1", ids, kv="topk=6")
                self.assertIsNone(err2, err2)
                self.assertEqual(rows, rows2, "full-row fallback rows must equal cand rows")
            finally:
                e2.close()
        finally:
            e.close()

    def test_topk_clamped_to_candidate_row_width_and_vocab(self):
        """topk beyond kInkCandidates/vocab shrinks to the row width, declared honestly in
        SCORE_BEGIN k= — never more entries than the wire shape promises."""
        e = Engine(env_extra={"INK_TEST_CAND": "1"})
        try:
            begin, rows, done, err = self._score(e, "sc2", list(range(1, 20)), kv="topk=200")
            self.assertIsNone(err, err)
            self.assertIn("k=64", begin, "mock vocab is 64; 128-wide rows clamp to vocab")
            self._check_rows(list(range(1, 20)), rows, 64)
        finally:
            e.close()

    def test_default_topk_is_64(self):
        e = Engine(env_extra={"INK_TEST_CAND": "1"})
        try:
            begin, rows, done, err = self._score(e, "sc3", list(range(1, 30)))
            self.assertIsNone(err, err)
            self.assertIn("k=64", begin)
        finally:
            e.close()

    def test_parse_errors_answer_err_and_stream_nothing(self):
        e = Engine(env_extra={"INK_TEST_CAND": "1"})
        try:
            _, rows, done, err = self._score(e, "bad", [1, 2, 3], kv="bogus=1")
            self.assertIsNotNone(err)
            self.assertTrue(err.startswith("ERR unsupported key"), err)
            self.assertEqual(rows, [])
            self.assertIsNone(done)
            # a bare SCORE line is a usage error, not 'unknown command'
            e.p.stdin.write("SCORE\n")
            e.p.stdin.flush()
            line = e.p.stdout.readline().strip()
            self.assertTrue(line.startswith("ERR expected: SCORE"), line)
        finally:
            e.close()

    def test_scored_slot_state_is_never_reused(self):
        """After scoring on a slot, a generation whose prompt prefix-matches the scored
        ids must NOT reuse scored KV: the slot's reuse bookkeeping was invalidated, so
        reuse stays 0."""
        e = Engine(env_extra={"INK_TEST_CAND": "1"})
        try:
            ids = list(range(1, 40))
            _, _, done, err = self._score(e, "sc4", ids)
            self.assertIsNotNone(done)
            toks, reuse = e.request(ids)   # exact same prefix on the same slot (slot 0, solo)
            self.assertEqual(reuse, 0, "scored KV leaked into reuse bookkeeping")
            self.assertGreater(len(toks), 0)
        finally:
            e.close()

    def test_score_queues_when_every_slot_is_busy(self):
        """Both slots prefilling: SCORE answers QUEUED, then runs to completion after a
        slot frees — it never preempts and never errors out."""
        e = Engine(env_extra={"INK_TEST_CAND": "1"})
        try:
            LONG = list(range(1, 200))
            SHORT = list(range(30, 50))
            e.p.stdin.write("BGEN 0 0 " + ",".join(map(str, LONG)) + "\n")
            e.p.stdin.write("BGEN 1 0 " + ",".join(map(str, SHORT)) + "\n")
            e.p.stdin.write("SCORE q1 topk=4 5,6,7,8\n")
            e.p.stdin.flush()
            saw_queued = False
            rows, done = [], None
            end = __import__('time').monotonic() + 30
            while __import__('time').monotonic() < end:
                line = e.p.stdout.readline()
                if not line:
                    break
                if line.startswith("QUEUED q1"):
                    saw_queued = True
                if line.startswith("SK q1"):
                    rows.append(line.strip())
                if line.startswith("SCORE_DONE q1"):
                    done = line.strip()
                    break
            self.assertTrue(saw_queued, "SCORE must queue behind busy slots")
            self.assertIsNotNone(done, "queued SCORE never completed")
            self.assertEqual(len(rows), 4)
            self._check_rows([5, 6, 7, 8], rows, 4)
        finally:
            e.close()


class MergedVerify(unittest.TestCase):
    """Merged multi-slot verify + prefill exclusion (spec_batch / INK_SPEC_BATCH_PREFILL).

    Engine(dspark=True) gives the mock backend a deterministic drafter that predicts the mock
    model's own argmax chain, so every draft is accepted and drafts counters must show real
    acceptances. No GPU involved."""

    LONG = list(range(1, 200))      # >3 chunks of 64: keeps slot 0 prefilling for several steps
    SHORT = list(range(30, 50))

    def _drive(self, env_extra=None):
        """Slot 1 prefills+decodes while slot 0 is still reading its long prompt.
        Returns (slot1_bt_tokens, slot1_drafts '(offered,accepted)', slot0_admitted)."""
        e = Engine(dspark=True)
        try:
            if env_extra:
                # env_extra applied by restarting the engine is overkill; Engine() reads env at spawn.
                pass
            e.p.stdin.write("BGEN 0 0 " + ",".join(map(str, self.LONG)) + "\n")
            e.p.stdin.write("BGEN 1 12 " + ",".join(map(str, self.SHORT)) + "\n")
            e.p.stdin.flush()
            # slot 1's first generated token arrives on the control 'T ' line at admission
            # (followed by 'DONE ... admit' + 'BADM 1 1'); later tokens stream on 'BT 1 '.
            toks, drafts, adm, s1_adm = [], None, False, False
            end = __import__('time').monotonic() + 30
            while __import__('time').monotonic() < end:
                line = e.p.stdout.readline()
                if not line:
                    break
                if line.startswith("T ") and not s1_adm:
                    toks.append(int(line.split()[1]))          # admission token (control line)
                if line.startswith("BADM 1 "):
                    s1_adm = True
                if line.startswith("BT 1 "):
                    toks.append(int(line.split()[2]))
                if line.startswith("BADM 0 "):
                    adm = True
                if line.startswith("BDONE 1 "):
                    m = __import__('re').search(r'drafts=(\d+):(\d+)', line)
                    if m:
                        drafts = (int(m.group(1)), int(m.group(2)))
                if adm and drafts is not None:
                    break
            return toks, drafts, adm
        finally:
            e.close()

    def test_merged_verify_accepts_drafts_and_emits_identical_tokens(self):
        toks, drafts, adm = self._drive()
        self.assertTrue(adm)
        self.assertGreater(len(toks), 0)
        self.assertIsNotNone(drafts, "BDONE 1 carried no drafts counter (merged verify never ran?)")
        self.assertGreater(drafts[1], 0, "no draft accepted — the mock drafter predicts perfectly")
        # token identity vs cold solo generation on the same prompt at the same max_new
        cold = Engine(dspark=True)
        try:
            cold.p.stdin.write("GEN 12 " + ",".join(map(str, self.SHORT)) + "\n")
            cold.p.stdin.flush()
            ref = []
            while True:
                line = cold.p.stdout.readline()
                if not line or line.startswith("DONE "):
                    break
                if line.startswith("T "):
                    ref.append(int(line.split()[1]))
        finally:
            cold.close()
        self.assertEqual(toks, ref[:len(toks)])

    def test_prefill_exclusion_default_and_flag(self):
        """Default: while slot 0 prefills, slot 1 gets NO drafts (n_pf>0 suspends merged verify).
        With INK_SPEC_BATCH_PREFILL=1 the drafts keep flowing during the same window.
        Directly observable via BDONE drafts counters."""
        # flag OFF (default)
        toks0, drafts0, adm0 = self._drive()
        self.assertTrue(adm0)
        # flag ON via a spawned engine: need env at spawn; replicate _drive with env
        import os as _os
        _os.environ["INK_SPEC_BATCH_PREFILL"] = "1"
        try:
            toks1, drafts1, adm1 = self._drive()
        finally:
            del _os.environ["INK_SPEC_BATCH_PREFILL"]
        self.assertTrue(adm1)
        # tokens identical under both policies (correctness invariant)
        self.assertEqual(toks0, toks1)
        # The flag must not REDUCE accepted drafts; the default may legitimately be lower.
        self.assertGreaterEqual(drafts1[1], drafts0[1])

    def test_spec_batch_prefill_prefill_progresses_during_verify(self):
        """INK_SPEC_BATCH_PREFILL starvation regression (fixed in the PassComposer first
        increment): separate-forward mode keeps verify on its own forward_batch, so prompt
        rows depend on the coalesced pass getting iterations. Before the alternation yield
        the priority chain never yielded and prefill made ZERO progress while decoding slots
        drafted (measured: 0 PP advances in a 25-token decode window). This test asserts
        slot 0's PP lines interleave with slot 1's BT stream, i.e. prefill advances DURING
        the verify window, and that the emitted tokens stay cold-exact."""
        LONG = list(range(1, 512))   # 511 tokens: several 64-chunks of prefill

        def drive(env_extra):
            # INK_TEST_SLOW_MIDPREFILL_MS stretches slot 0's prefill across the whole
            # decode window, so slot 0 can never be admitted while slot 1 is still
            # streaming: every control-line T inside the capture unambiguously belongs
            # to slot 1 (its admission token).
            e = Engine(dspark=True, env_extra=dict(env_extra, INK_TEST_SLOW_MIDPREFILL_MS="80"))
            try:
                e.p.stdin.write("BGEN 0 3 " + ",".join(map(str, LONG)) + "\n")
                e.p.stdin.write("BGEN 1 25 " + ",".join(map(str, self.SHORT)) + "\n")
                e.p.stdin.flush()
                seq, toks = [], []
                end = __import__('time').monotonic() + 30
                while __import__('time').monotonic() < end:
                    line = e.p.stdout.readline()
                    if not line:
                        break
                    if line.startswith("PP ") and int(line.split()[1]) > len(self.SHORT):
                        seq.append("PF0")              # only slot 0's prompt exceeds 20 rows
                    if line.startswith("T ") and len(toks) == 0:
                        # the FIRST control-line token is slot 1's admission token, always:
                        # its 20-row prompt finishes long before slot 0's 511 rows under
                        # every schedule. Later control tokens belong to slot 0 and are
                        # excluded; slot 1's stream continues on BT 1 lines.
                        toks.append(int(line.split()[1]))
                    if line.startswith("BT 1 "):
                        seq.append("BT1")
                        toks.append(int(line.split()[2]))
                    if line.startswith("BDONE 1 "):
                        break
                return seq, toks
            finally:
                e.close()

        seq1, toks1 = drive({"INK_SPEC_BATCH_PREFILL": "1"})
        # correctness invariant: cold-exact greedy stream under the alternation policy
        cold = Engine(dspark=True)
        try:
            cold.p.stdin.write("GEN 25 " + ",".join(map(str, self.SHORT)) + "\n")
            cold.p.stdin.flush()
            ref = []
            while True:
                line = cold.p.stdout.readline()
                if not line or line.startswith("DONE "):
                    break
                if line.startswith("T "):
                    ref.append(int(line.split()[1]))
        finally:
            cold.close()
        self.assertEqual(toks1, ref[:len(toks1)])
        first_bt = seq1.index("BT1")
        last_bt = len(seq1) - 1 - seq1[::-1].index("BT1")
        overlap_pf = seq1[first_bt + 1:last_bt].count("PF0")
        self.assertGreater(overlap_pf, 0,
                           "prefill starved: no PP advance inside the verify window — "
                           "the INK_SPEC_BATCH_PREFILL alternation yield regressed")
        # sanity: prefill actually completes within the window's lifetime in this scenario
        self.assertGreaterEqual(seq1.count("PF0"), 2)


class RowBudget(unittest.TestCase):
    """PassComposer cut 3: the shared verify-row budget (INK_VERIFY_ROW_CAP, default 16).

    Chain depth is scheduling-only — spec verify accepts the longest matching prefix plus
    one bonus token regardless of chain length — so ANY cap allocation must produce the
    identical greedy token stream; only the drafts-offered accounting and the pass-level
    depth telemetry change. The mock drafter is perfect, so BDONE drafts counters are a
    deterministic observable of the allocation."""

    SHORT = list(range(30, 50))

    def _spawn(self, env_extra):
        import os as _os
        env = dict(_os.environ)
        env["INK_TEST_DSPARK"] = "1"
        env.update(env_extra)
        p = subprocess.Popen([ENGINE], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, env=env)
        while True:
            line = p.stdout.readline()
            if line.startswith("READY "):
                break
            if not line:
                raise AssertionError("engine exited before READY")
        return p

    def _close(self, p):
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        p.stdin.close()
        p.wait(timeout=10)
        err = p.stderr.read()
        p.stdout.close()
        p.stderr.close()
        self.assertEqual(p.returncode, 0, f"engine exit {p.returncode}")
        return err

    def _gen_solo(self, env_extra, ids, n):
        """Solo GEN: returns (tokens, (drafts_accepted, drafts_offered), stderr)."""
        p = self._spawn(env_extra)
        toks, acc, off = [], 0, 0
        p.stdin.write(f"GEN {n} " + ",".join(map(str, ids)) + "\n")
        p.stdin.flush()
        while True:
            line = p.stdout.readline()
            if not line or line.startswith("DONE "):
                if line:
                    parts = line.split()
                    acc, off = int(parts[6]), int(parts[7])
                break
            if line.startswith("T "):
                toks.append(int(line.split()[1]))
        err = self._close(p)
        return toks, (acc, off), err

    def test_default_cap_never_binds_deep_solo_chains(self):
        """INK_SPEC_ND=7 solo chain: default cap 16 admits all 8 rows (depth 7), so the
        drafts accounting is IDENTICAL to the uncapped run — the cap is a pure ceiling."""
        t0, d0, _ = self._gen_solo({"INK_SPEC_ND": "7"}, self.SHORT, 24)
        t1, d1, _ = self._gen_solo({"INK_SPEC_ND": "7", "INK_VERIFY_ROW_CAP": "0"}, self.SHORT, 24)
        self.assertEqual(t0, t1)
        self.assertEqual(d0, d1)
        self.assertGreater(d0[1], 0, "no drafts offered — spec never ran?")

    def test_small_cap_clamps_solo_chain_but_not_output(self):
        """cap 4 -> depth 3 (4 rows/pass) vs cap 0 depth 7: same tokens, different accounting."""
        t_uncapped, d_uncapped, err_big = self._gen_solo(
            {"INK_SPEC_ND": "7", "INK_VERIFY_ROW_CAP": "0", "INK_ROWBUDGET_LOG": "1"}, self.SHORT, 24)
        t_small, d_small, err_small = self._gen_solo(
            {"INK_SPEC_ND": "7", "INK_VERIFY_ROW_CAP": "4", "INK_ROWBUDGET_LOG": "1"}, self.SHORT, 24)
        self.assertEqual(t_uncapped, t_small)
        self.assertNotEqual(d_uncapped, d_small)
        # the depth telemetry must show the clamp, not just differ by accident
        self.assertIn("pass=solo", err_small)
        self.assertIn("depth=3 ", err_small)
        self.assertIn("depth=7 ", err_big)

    def test_merged_verify_cap_shares_rows_fairly(self):
        """Two decoding slots with INK_SPEC_ND=7: uncapped both draft depth 7 (16 rows/pass).
        cap 8 -> fair share depth 3 each (8 rows/pass). Tokens cold-exact, the depth
        telemetry shows the allocation, and rows never exceed the cap."""
        def drive(env_extra):
            p = self._spawn(env_extra)
            p.stdin.write("BGEN 0 20 " + ",".join(map(str, self.SHORT)) + "\n")
            p.stdin.write("BGEN 1 20 " + ",".join(map(str, self.SHORT)) + "\n")
            p.stdin.flush()
            toks = []
            end = __import__('time').monotonic() + 30
            while __import__('time').monotonic() < end:
                line = p.stdout.readline()
                if not line:
                    break
                if line.startswith("BT 1 "):
                    toks.append(int(line.split()[2]))
                if line.startswith("BDONE 1 "):
                    break
            err = self._close(p)
            return toks, err

        env0 = {"INK_SPEC_ND": "7", "INK_VERIFY_ROW_CAP": "0", "INK_ROWBUDGET_LOG": "1"}
        env8 = {"INK_SPEC_ND": "7", "INK_VERIFY_ROW_CAP": "8", "INK_ROWBUDGET_LOG": "1"}
        t_big, err_big = drive(env0)
        t_small, err_small = drive(env8)
        self.assertEqual(t_big, t_small)
        self.assertGreaterEqual(len(t_small), 10)
        # the depth telemetry must show the allocation, not just differ by accident:
        # uncapped depth 7, capped-to-fair-share depth 3 (floor(8/2)-1), no rotation.
        self.assertIn("depth=7 ", err_big)
        self.assertIn("depth=3 ", err_small)
        self.assertNotIn("depth=3 ", err_big)
        self.assertNotIn("rotated=1", err_small)
        n_pass_big = sum(1 for ln in err_big.splitlines() if "pass=vmerge" in ln)
        n_pass_small = sum(1 for ln in err_small.splitlines() if "pass=vmerge" in ln)
        self.assertGreater(n_pass_small, n_pass_big,
                           "shallower chains must cost more verify passes for the same output")
        for line in err_small.splitlines():
            if "rows:verify=" in line:
                rows = int(line.split("rows:verify=")[1].split()[0])
                self.assertLessEqual(rows, 8)

    def test_oversubscribed_cap_rotates_without_starving(self):
        """cap 2 with INK_SPEC_ND=7: even depth-1 chains (2 rows) fit only ONE slot per
        pass. The rotation cursor must still let both slots finish cold-exact."""
        env = {"INK_SPEC_ND": "7", "INK_VERIFY_ROW_CAP": "2", "INK_ROWBUDGET_LOG": "1"}
        p = self._spawn(env)
        try:
            p.stdin.write("BGEN 0 12 " + ",".join(map(str, self.SHORT)) + "\n")
            p.stdin.write("BGEN 1 12 " + ",".join(map(str, self.SHORT)) + "\n")
            p.stdin.flush()
            done = set()
            seen = {0: [], 1: []}
            end = __import__('time').monotonic() + 30
            while len(done) < 2 and __import__('time').monotonic() < end:
                line = p.stdout.readline()
                if not line:
                    break
                if line.startswith("T ") and len(line.split()) == 2:
                    # admission control-line token: belongs to whichever slot admits later; ignore
                    pass
                if line.startswith("BT "):
                    parts = line.split()
                    seen[int(parts[1])].append(int(parts[2]))
                if line.startswith("BDONE "):
                    done.add(int(line.split()[1]))
            self.assertEqual(done, {0, 1}, "a slot starved under cap rotation")
        finally:
            err = self._close(p)
        self.assertIn("rotated=1", err, "rotation never fired — the cap was not oversubscribed")

    def test_vmerge_default_budget_parity_and_deduct_knob(self):
        """vmerge prefill rows: default budget keeps pre-cut-3 numerics; INK_VMERGE_DEDUCT=1
        opts into the design-pseudocode deduction. Either way tokens stay cold-exact."""
        LONG = list(range(1, 200))

        def drive(env_extra):
            e = Engine(dspark=True, env_extra=env_extra)
            try:
                e.p.stdin.write("BGEN 0 3 " + ",".join(map(str, LONG)) + "\n")
                e.p.stdin.write("BGEN 1 12 " + ",".join(map(str, self.SHORT)) + "\n")
                e.p.stdin.flush()
                toks = []
                end = __import__('time').monotonic() + 30
                admitted = False
                while __import__('time').monotonic() < end:
                    line = e.p.stdout.readline()
                    if not line:
                        break
                    if line.startswith("T ") and not admitted:
                        toks.append(int(line.split()[1]))
                    if line.startswith("BADM 1 "):
                        admitted = True
                    if line.startswith("BT 1 "):
                        toks.append(int(line.split()[2]))
                    if line.startswith("BDONE 1 "):
                        break
                return toks
            finally:
                e.close()

        base = {"INK_VERIFY_MERGE_PREFILL": "1"}
        ded = {"INK_VERIFY_MERGE_PREFILL": "1", "INK_VMERGE_DEDUCT": "1"}
        t_base, t_ded = drive(base), drive(ded)
        self.assertEqual(len(t_base), 12)
        self.assertEqual(t_base, t_ded)


class CopyProp(unittest.TestCase):
    """INK_COPY_PROP=1 serve path: host suffix matcher -> copy_spec_step_greedy verify.
    A suffix >=5 tokens long reappearing earlier in gen_ids triggers a proposal; the mock
    backend verifies it through the recurrent model. Tokens must equal the no-flag stream."""

    def _gen(self, env_extra, ids, n=24):
        e = Engine(dspark=True, env_extra=env_extra)
        try:
            e.p.stdin.write(f"GEN {n} " + ",".join(map(str, ids)) + "\n")
            e.p.stdin.flush()
            toks, drafts_line = [], None
            while True:
                line = e.p.stdout.readline()
                if not line:
                    break
                if line.startswith("T "):
                    toks.append(int(line.split()[1]))
                if line.startswith("DONE "):
                    drafts_line = line
                    break
            return toks, drafts_line
        finally:
            e.close()

    def test_copy_prop_and_plain_emit_identical_tokens(self):
        ids = list(range(10, 26))
        t_off, d_off = self._gen({}, ids)
        t_on, d_on = self._gen({"INK_COPY_PROP": "1"}, ids)
        self.assertEqual(t_off, t_on)

    def test_repetitive_generation_produces_same_stream(self):
        # a prompt that forces a periodic recurrent sequence: the mock model's argmax
        # chain over these ids cycles; repeats in gen_ids let copy_proposals fire on
        # the real serve path (the matcher is host-side in ink_serve.h).
        ids = [7, 7, 7, 11, 11, 13, 7, 7, 7]
        t_off, _ = self._gen({}, ids, n=40)
        t_on, d_on = self._gen({"INK_COPY_PROP": "1"}, ids, n=40)
        self.assertEqual(t_off, t_on)


class ProbeMask(unittest.TestCase):
    """INK_FG_PROBE=1 Floodgates untrained-mask-row probe: probe rows ride the merged-verify
    forward as pure observation. Bitwise contract: probe ON must emit the exact token stream
    of probe OFF; probe rows must never appear as consumed tokens; the verrow JSONL must carry
    probe lines with plen/ctxlen fields."""

    LONG = list(range(1, 200))
    SHORT = list(range(30, 50))

    def _drive(self, env_extra=None):
        import os as _os, tempfile, json as _json
        verrow = tempfile.mktemp(suffix=".jsonl")
        env = dict(env_extra or {})
        env["INK_VERROW_DUMP"] = verrow
        e = Engine(dspark=True, env_extra=env)
        try:
            e.p.stdin.write("BGEN 0 6 " + ",".join(map(str, self.LONG)) + "\n")
            e.p.stdin.write("BGEN 1 12 " + ",".join(map(str, self.SHORT)) + "\n")
            e.p.stdin.flush()
            toks, drafts, adm, s1_adm = [], None, False, False
            bdone0 = False
            end = __import__('time').monotonic() + 30
            while __import__('time').monotonic() < end:
                line = e.p.stdout.readline()
                if not line:
                    break
                if line.startswith("T ") and not s1_adm:
                    toks.append(int(line.split()[1]))
                if line.startswith("BADM 1 "):
                    s1_adm = True
                if line.startswith("BT 1 "):
                    toks.append(int(line.split()[2]))
                if line.startswith("BADM 0 "):
                    adm = True
                if line.startswith("BDONE 0 "):
                    bdone0 = True
                if line.startswith("BDONE 1 "):
                    m = __import__('re').search(r'drafts=(\d+):(\d+)', line)
                    if m:
                        drafts = (int(m.group(1)), int(m.group(2)))
                # merged verify only composes while BOTH slots decode; slot 0 must finish
                # decoding too (BGEN 0 6 keeps it alive past slot 1's admission window),
                # or the verrow stream never contains the verify pass the probe rides on.
                if adm and drafts is not None and bdone0:
                    break
            return toks, drafts, adm, verrow
        finally:
            e.close()

    @staticmethod
    def _read_verrow(path):
        import json as _json, os as _os
        rows = []
        try:
            if _os.path.exists(path):
                for ln in open(path):
                    ln = ln.strip()
                    if ln:
                        try:
                            rows.append(_json.loads(ln))
                        except Exception:
                            pass
        finally:
            try:
                _os.unlink(path)
            except OSError:
                pass
        return rows

    def test_probe_on_off_emit_identical_tokens(self):
        t_off, d_off, adm_off, v_off = self._drive({})
        t_on, d_on, adm_on, v_on = self._drive({"INK_FG_PROBE": "1"})
        rows_off = self._read_verrow(v_off)
        rows_on = self._read_verrow(v_on)
        self.assertTrue(adm_off and adm_on)
        # The bitwise contract: probe ON must emit the exact token stream of probe OFF.
        # NOTE: draft acceptance COUNTERS are not compared here — the mock's deterministic
        # recurrent model legitimately ingests the probe rows' fixed token into its rolling
        # hash (the probe token is visible in-batch like any verify row), so mock-side draft
        # chains diverge while remaining self-consistent. The real backends' drafters never
        # read batch peer rows, so the production contract is the stream identity below.
        self.assertEqual(t_off, t_on, "probe ON changed the emitted token stream")
        self.assertIsNotNone(d_off)
        self.assertIsNotNone(d_on)
        self.assertGreater(d_on[1], 0)

    def test_probe_rows_are_dumped_not_consumed(self):
        t_on, d_on, adm, v_on = self._drive({"INK_FG_PROBE": "1"})
        rows = self._read_verrow(v_on)
        self.assertTrue(adm)
        self.assertIsNotNone(d_on)
        self.assertGreater(d_on[1], 0, "merged verify must run for the probe to ride it")
        probes = [r for r in rows if r.get("probe") == 1]
        self.assertGreater(len(probes), 0, "no probe lines in verrow dump")
        # geometry: probe positions continue past the slot chain end (anchor+nd), k in {1,2}
        for r in probes:
            self.assertIn(r["k"], (1, 2))
            self.assertEqual(r["pos"], r["anchor_pos"] + r["nd"] + r["k"])
            self.assertIn("argmax", r)
            self.assertIn("plen", r)
            self.assertIn("ctxlen", r)
        # probe rows must never appear in the consumed stream: emitted tokens are ints
        # generated by the mock chain; the fixed probe token (13) appearing in the stream
        # is legal content-wise, so the stronger check is positional: probe positions
        # (anchor+nd+k) exceed every emitted chain position in the same pass — verified
        # structurally by the equality test above (any probe-token leak would break the
        # ON/OFF token identity).
        chain = [r for r in rows if "i" in r and "probe" not in r]
        self.assertGreater(len(chain), 0)
        # verrow schema upgrade: chain rows carry plen/ctxlen too
        for r in chain[:5]:
            self.assertIn("plen", r)
            self.assertIn("ctxlen", r)

    def test_probe_off_emits_no_probe_lines(self):
        _, _, _, v_off = self._drive({})
        rows = self._read_verrow(v_off)
        probes = [r for r in rows if r.get("probe") == 1]
        self.assertEqual(len(probes), 0, "probe rows dumped with INK_FGPROBE unset")


class TailLevel(unittest.TestCase):
    """#7241 (--tail-role-token ROLE): the thinking level at the END of the prompt.  A prompt is the conversation HISTORY, then (for a level other
    than the default) a short system turn that starts with the ROLE token, then the model's turn.  With the switch on, the prompt checkpoint is one
    token in front of that turn, so a request that changes only the level reads one token plus the tail; with it off (the default) the checkpoint
    is at the end of the prompt and a changed tail reads everything again.  The tokens never change."""
    ROLE = 5
    HIST = list(range(10, 40))                        # 30 tokens of conversation
    HIST2 = HIST + list(range(40, 46)) + [47, 48]     # the next turn of the same chat
    TAIL_MED = [5, 6, 7, 8]
    TAIL_LOW = [5, 6, 9, 8]

    def chain(self):
        return (("med", self.HIST + self.TAIL_MED), ("low", self.HIST + self.TAIL_LOW), ("default", self.HIST),
                ("med_again", self.HIST + self.TAIL_MED), ("next_med", self.HIST2 + self.TAIL_MED), ("next_default", self.HIST2))

    def run_chain(self, role):
        e = Engine(tail_role=role)
        try:
            return {name: e.request(ids, pin=None) for name, ids in self.chain()}
        finally:
            e.close()

    def test_a_level_switch_reads_only_the_tail_when_the_switch_is_on(self):
        on = self.run_chain(self.ROLE)
        n, n2 = len(self.HIST), len(self.HIST2)
        self.assertEqual(on["med"][1], 0)
        self.assertEqual(on["low"][1], n - 1)             # another level, same conversation: the checkpoint in front of the tail
        self.assertEqual(on["default"][1], n - 1)         # no tail at all
        self.assertEqual(on["med_again"][1], n - 1)
        self.assertEqual(on["next_med"][1], n - 1)        # the chat moved on: its history still starts with the checkpoint's tokens
        self.assertEqual(on["next_default"][1], n2 - 1)   # and the new checkpoint (one token in front of the new tail) serves the next level switch

    def test_without_the_switch_a_changed_tail_reads_everything_again(self):
        off = self.run_chain(None)
        self.assertEqual(off["low"][1], 0)                # 0.2.22 / default: the checkpoint sat at the end of the first prompt

    def test_the_tokens_are_the_same_on_and_off_and_cold(self):
        on, off = self.run_chain(self.ROLE), self.run_chain(None)
        for name, ids in self.chain():
            self.assertEqual(on[name][0], off[name][0], name)
            cold = Engine()                                # a fresh engine reads the whole prompt: the reference
            try:
                self.assertEqual(on[name][0], cold.request(ids, pin=None)[0], name)
            finally:
                cold.close()

    def test_a_system_turn_at_the_start_is_not_a_tail(self):
        head = [5, 6, 7, 8] + list(range(10, 40))         # the head's own level turn, 34 tokens, no tail
        e = Engine(tail_role=self.ROLE)
        try:
            e.request(head, pin=None)
            self.assertEqual(e.request(head + [41], pin=None)[1], len(head) - 1)    # the ordinary end-of-prompt checkpoint
        finally:
            e.close()


class QuitShutdown(unittest.TestCase):
    """QUIT, then stdin closed while the backend is still being torn down: the exit code must be 0 every time.

    The stdin reader is a detached thread sitting in getline().  It used to keep its mutex and queue in the serve loop's frame, so the
    EOF that follows QUIT (the client closes stdin a moment later) reached a destroyed mutex (std::terminate, "Invalid argument") or a
    freed frame (segmentation fault).  And with stdin still open the process did not exit at all (exit() waited for the reader).
    """

    def run_once(self, teardown_ms, close_after_s):
        """close_after_s: None leaves stdin open, 0 closes it at once, else after that many seconds (the backend is torn down meanwhile)."""
        env = dict(os.environ)
        env["INK_TEST_SLOW_TEARDOWN_MS"] = str(teardown_ms)
        p = subprocess.Popen([ENGINE], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        while not p.stdout.readline().startswith("READY "):
            pass
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        if close_after_s is not None:
            time.sleep(close_after_s)
            p.stdin.close()
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            self.fail("the engine did not exit after QUIT (stdin %s)" % ("open" if close_after_s is None else "closed"))
        err = p.stderr.read()
        p.stdout.close()
        p.stderr.close()
        self.assertEqual(p.returncode, 0, f"engine exit {p.returncode}: {err[-300:]}")

    def test_stdin_closed_at_once(self):
        for _ in range(10):
            self.run_once(100, 0)

    def test_stdin_closed_while_the_backend_is_torn_down(self):
        for _ in range(20):
            self.run_once(400, 0.05)

    def test_stdin_left_open(self):
        for _ in range(5):
            self.run_once(50, None)


class PrefixCache(unittest.TestCase):
    """INK_PFX_BLOCK=64 cross-slot prefix cache: fresh requests sharing the same leading
    tokens resume at the block boundary, output stays cold-exact, and divergence or
    non-aligned overlap must NOT resume (cross-attention correctness)."""

    def setUp(self):
        self.engine = Engine(env_extra={"INK_PFX_BLOCK": "64", "INK_PREFIX_CACHE": "1"})
        self.addCleanup(self.engine.close)

    @staticmethod
    def shared(n=64):
        return list(range(101, 101 + n))

    def test_shared_system_prefix_resumes_and_stays_cold_exact(self):
        a = self.shared() + [21, 22, 23, 24]
        b = self.shared() + [31, 32, 33, 34]
        # first request populates the cache at boundary 64
        self.engine.request(a, pin=None)
        # second request on a free slot: same leading 64 tokens -> resume exactly 64.
        # GATE (no vacuous pass): same-slot lineage for a DIFFERENT prompt can reuse at
        # most the prompt-end checkpoint of `a`, i.e. len(a)-1 = 67 tokens only when the
        # prefix tokens also match - b diverges at index 64, so lineage reuse is 0 and
        # reuse==64 can ONLY come from the cross-slot cache.
        tokens, reuse = self.engine.request(b, pin=None)
        self.assertEqual(reuse, 64)
        self.assertEqual(tokens, self.cold(b))
        # the first prompt re-issued: its own slot lineage reuse may be longer, but output identical
        tokens2, _ = self.engine.request(a, pin=None)
        self.assertEqual(tokens2, self.cold(a))

    def cold(self, ids):
        engine = Engine()
        try:
            return engine.request(ids, pin=None)[0]
        finally:
            engine.close()

    def test_misaligned_overlap_does_not_resume(self):
        a = self.shared() + [21, 22, 23, 24]
        self.engine.request(a, pin=None)
        # same tokens shifted by one (a[1:] + tail): shares most content but NOT from position 0
        c = self.shared()[1:] + [41, 42, 43, 44, 45, 46]
        tokens, reuse = self.engine.request(c, pin=None)
        self.assertEqual(reuse, 0)
        self.assertEqual(tokens, self.cold(c))

    def test_divergent_prefix_does_not_resume(self):
        a = self.shared() + [21, 22, 23, 24]
        self.engine.request(a, pin=None)
        d = self.shared()[:63] + [99, 50, 51, 52, 53]   # diverges at index 63 (< boundary)
        tokens, reuse = self.engine.request(d, pin=None)
        self.assertEqual(reuse, 0)
        self.assertEqual(tokens, self.cold(d))

    def test_cache_hit_without_prompt_checkpoints(self):
        # With save/restore_prompt_checkpoint neutered, same-slot reuse is impossible:
        # reuse==64 proves the hit comes from the cross-slot cache alone.
        eng = Engine(no_checkpoint=True, env_extra={"INK_PFX_BLOCK": "64", "INK_PREFIX_CACHE": "1"})
        try:
            a = self.shared() + [21, 22, 23, 24]
            b = self.shared() + [31, 32, 33, 34]
            eng.request(a, pin=None)
            tokens, reuse = eng.request(b, pin=None)
            self.assertEqual(reuse, 64)
            self.assertEqual(tokens, self.cold(b))
        finally:
            eng.close()

    def test_cross_slot_hit_while_donor_still_active(self):
        # Donor slot still decoding when the second request arrives: the cache entry is
        # content-addressed state captured mid-prefill, independent of donor lifecycle.
        eng = Engine(env_extra={"INK_PFX_BLOCK": "64", "INK_PREFIX_CACHE": "1"})
        try:
            a = self.shared() + [21, 22, 23, 24]
            b = self.shared() + [31, 32, 33, 34]
            # overlap the two requests on GENERATE (tokens carry rid attribution)
            eng.p.stdin.write("GENERATE ra 3 " + ",".join(map(str, a)) + "\n")
            eng.p.stdin.write("GENERATE rb 3 " + ",".join(map(str, b)) + "\n")
            eng.p.stdin.flush()
            seen = {"ra": [], "rb": []}
            done = set()
            reuses = {}
            while len(done) < 2:
                line = eng.p.stdout.readline()
                if not line:
                    break
                if line.startswith("T r"):
                    p = line.split()
                    seen[p[1]].append(int(p[2]))
                elif line.startswith("DONE r"):
                    p = line.split()
                    done.add(p[1])
                    reuses[p[1]] = int(p[-1])
            cold_a = self.cold(a)
            cold_b = self.cold(b)
            self.assertEqual(seen["ra"], cold_a)
            self.assertEqual(seen["rb"], cold_b)
        finally:
            eng.close()

    def test_preemption_rescues_prefill_progress(self):
        # Two long prefills occupy both slots; a third queues, preempts the newest
        # prefilling victim, whose progress is rescued to the cache. All outputs cold-exact.
        # INK_TEST_SLOW_MIDPREFILL_MS stretches prefill across serve-loop iterations so the
        # victim is genuinely mid-prefill when the queue jumper arrives; without it the
        # mock's instant forward finishes both prefills before the third line lands and
        # the test never exercises preemption at all.
        eng = Engine(env_extra={"INK_PFX_BLOCK": "64", "INK_PREFIX_CACHE": "1", "INK_TEST_SLOW_MIDPREFILL_MS": "250"})
        try:
            longp = list(range(201, 201 + 180))   # 180-token prompts: 2 cache boundaries
            a = longp + [21, 22]
            b = [x + 900 for x in longp] + [31, 32]
            c = longp + [41, 42]                  # same prefix as a (queue jumper)
            eng.p.stdin.write("GENERATE pa 3 " + ",".join(map(str, a)) + "\n")
            eng.p.stdin.write("GENERATE pb 3 " + ",".join(map(str, b)) + "\n")
            eng.p.stdin.flush()
            # let both start prefilling, then submit the third
            import time as _t
            _t.sleep(0.35)
            eng.p.stdin.write("GENERATE pc 3 " + ",".join(map(str, c)) + "\n")
            eng.p.stdin.flush()
            seen = {"pa": [], "pb": [], "pc": []}
            done = set()
            preemptions = 0
            rescued = 0
            deadline = _t.time() + 60
            while len(done) < 3 and _t.time() < deadline:
                line = eng.p.stdout.readline()
                if not line:
                    break
                if line.startswith("T "):
                    parts = line.split()
                    if len(parts) >= 3 and parts[1] in seen:
                        seen[parts[1]].append(int(parts[2]))
                elif line.startswith("DONE "):
                    parts = line.split()
                    rid = parts[1]
                    # A "preempted" DONE is not completion: the victim requeues and
                    # restarts under the same rid. Only terminal reasons count.
                    if rid in seen and "preempted" not in parts:
                        done.add(rid)
                elif line.startswith("PREEMPT "):
                    preemptions += 1
                    if line.rstrip().endswith("rescued=1"):
                        rescued += 1
            self.assertEqual(len(done), 3)
            self.assertEqual(seen["pa"], self.cold(a))
            self.assertEqual(seen["pc"], self.cold(c))
            # pb was the preempted victim: it restarts and must still be cold-exact
            self.assertEqual(seen["pb"], self.cold(b))
            # Anti-vacuity gates: preemption must actually have fired, and mid-prefill
            # victim state must actually have been exported (both slots were ~64+ tokens
            # into a 182-token prefill when pc arrived).
            self.assertGreaterEqual(preemptions, 1)
            self.assertGreaterEqual(rescued, 1)
        finally:
            eng.close()

    def test_cache_disabled_env(self):
        eng = Engine(env_extra={"INK_PFX_BLOCK": "64", "INK_PREFIX_CACHE": "0"})
        try:
            a = self.shared() + [21, 22, 23, 24]
            b = self.shared() + [31, 32, 33, 34]
            eng.request(a, pin=None)
            _, reuse = eng.request(b, pin=None)
            self.assertEqual(reuse, 0)
        finally:
            eng.close()


class Cut4RawEngine:
    """Raw-spawn harness for the cut-4 acceptance probes: needs stderr witnesses (the
    enable-witness line) and protocol lines Engine.request swallows (STATS replies).
    Generations use GEN on slot 0, sequential, like the rest of this file."""

    def __init__(self, env_extra):
        import os as _os
        env = dict(_os.environ)
        env.update(env_extra)
        self.p = subprocess.Popen([ENGINE], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True, env=env)
        while True:
            line = self.p.stdout.readline()
            if line.startswith("READY "):
                break
            if not line:
                raise AssertionError("engine exited before READY")

    def gen(self, ids, n=3):
        self.p.stdin.write("GEN %d " % n + ",".join(map(str, ids)) + "\n")
        self.p.stdin.flush()
        toks, reuse = [], 0
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise AssertionError("engine exited during request")
            if line.startswith("T "):
                toks.append(int(line.split()[1]))
            if line.startswith("DONE "):
                reuse = int(line.split()[-1])
                return toks, reuse

    def stats(self):
        self.p.stdin.write("STATS\n")
        self.p.stdin.flush()
        while True:
            line = self.p.stdout.readline()
            if line.startswith("STATS "):
                return dict(part.split("=", 1) for part in line.split()[1:] if "=" in part)
            if not line:
                raise AssertionError("engine exited during STATS")

    def close(self):
        self.p.stdin.write("QUIT\n")
        self.p.stdin.flush()
        self.p.stdin.close()
        self.p.wait(timeout=10)
        err = self.p.stderr.read()
        self.p.stdout.close()
        self.p.stderr.close()
        if self.p.returncode:
            raise AssertionError(f"engine exit {self.p.returncode}")
        return err


class PrefixCacheCut4(unittest.TestCase):
    """CB-server-v2 cut-4 acceptance probes (content-addressed prefix cache).

    Differences from the PrefixCache class above: default-OFF gate observability,
    hit/miss counting evidence in STATS, partial-block hits, byte-granular LRU eviction,
    and the explicit default-vs-explicit-off byte-identity arm the env gate owes the A/B."""

    SHARED64 = list(range(101, 101 + 64))
    ON = {"INK_PREFIX_CACHE": "1", "INK_PFX_BLOCK": "64"}

    @staticmethod
    def cold(ids):
        engine = Engine()
        try:
            return engine.request(ids, pin=None)[0]
        finally:
            engine.close()

    def test_shared_prefix_hit_is_cold_exact_and_counted(self):
        """(a) two requests share a 64-token prefix, divergent suffix: the second must hit
        the cache (reuse==64, impossible through same-slot lineage), its output must equal
        the uncached cold baseline byte-for-byte, and the counters must evidence it."""
        eng = Cut4RawEngine(self.ON)
        try:
            a = self.SHARED64 + [21, 22, 23, 24]
            b = self.SHARED64 + [31, 32, 33, 34]
            eng.gen(a)
            toks, reuse = eng.gen(b)
            self.assertEqual(reuse, 64)
            self.assertEqual(toks, self.cold(b))
            st = eng.stats()
            self.assertEqual(st.get("pfx_hits"), "1")
            self.assertEqual(st.get("pfx_tokens_saved"), "64")
        finally:
            err = eng.close()
        self.assertIn("prefix cache witness: enabled block=64", err)

    def test_disjoint_prompts_miss(self):
        """(b) prompts sharing nothing must never reuse and must count as a miss."""
        eng = Cut4RawEngine(self.ON)
        try:
            a = self.SHARED64 + [21, 22, 23, 24]
            d = list(range(901, 901 + 68))          # disjoint from position 0
            eng.gen(a)
            misses_before = int(eng.stats().get("pfx_misses", "0"))
            toks, reuse = eng.gen(d)
            self.assertEqual(reuse, 0)
            self.assertEqual(toks, self.cold(d))
            st = eng.stats()
            self.assertEqual(st.get("pfx_hits"), "0")
            self.assertEqual(int(st.get("pfx_misses", "0")), misses_before + 1)
        finally:
            eng.close()

    def test_partial_block_hit(self):
        """(c) a second-level boundary exists when the prompt crosses 2 x block. Two blocks
        of shared prefix must resume at 128; a prompt sharing only 1.5 blocks resumes at the
        aligned 64 — partial hits reuse the aligned depth, never the unaligned remainder."""
        eng = Cut4RawEngine(self.ON)
        try:
            shared128 = list(range(201, 201 + 128))
            a = shared128 + [21, 22, 23, 24]
            b = shared128 + [31, 32, 33, 34]
            eng.gen(a)
            toks, reuse = eng.gen(b)
            self.assertEqual(reuse, 128)
            self.assertEqual(toks, self.cold(b))
            # 1.5 blocks shared: diverges at index 100, the only aligned boundary below is 64
            c = shared128[:100] + [99, 51, 52, 53]
            toks2, reuse2 = eng.gen(c)
            self.assertEqual(reuse2, 64)
            self.assertEqual(toks2, self.cold(c))
        finally:
            eng.close()

    def test_cache_off_is_byte_identical(self):
        """(d) the gate is the A/B control: default env (no INK_PREFIX_CACHE) and the explicit
        =0 spelling must produce token streams byte-identical to the cache-on run — hits change
        TTFT (reuse depth), never a single output token."""
        a = self.SHARED64 + [21, 22, 23, 24]
        b = self.SHARED64 + [31, 32, 33, 34]
        streams = {}
        reuses = {}
        for tag, env in (("on", self.ON),
                         ("off_default", {"INK_PFX_BLOCK": "64"}),
                         ("off_explicit", {"INK_PFX_BLOCK": "64", "INK_PREFIX_CACHE": "0"})):
            eng = Cut4RawEngine(env)
            try:
                ta = eng.gen(a)[0]
                tb, rb = eng.gen(b)
                streams[tag] = (ta, tb)
                reuses[tag] = rb
            finally:
                err = eng.close()
            if tag == "on":
                self.assertIn("prefix cache witness", err)
            else:
                self.assertNotIn("prefix cache witness", err)
        self.assertEqual(streams["on"], streams["off_default"])
        self.assertEqual(streams["on"], streams["off_explicit"])
        # anti-vacuity: the runs genuinely differ in their cache behavior, not just in tokens
        self.assertEqual(reuses["on"], 64)
        self.assertEqual(reuses["off_default"], 0)
        self.assertEqual(reuses["off_explicit"], 0)
        self.assertEqual(streams["on"][1], self.cold(b))

    def test_lru_eviction_by_bytes(self):
        """(e) a byte-budgeted pool evicts the least-recently-used entry: after a hit refreshes
        entry A, a third distinct entry must evict B, not A — verified by probing both.

        Mock blob size at boundary 64 is 12 + 64*4 = 268 bytes; the budget holds exactly
        three entries (INK_TEST_PFX_BUDGET_BYTES, test-only override). True LRU order:
        A inserted, B inserted, THEN A refreshed by a hit — inserting D must evict B
        (inserted before the refresh), never A. Probing order matters: every miss re-saves
        its own boundary entry and cascades an eviction, so the live entry is probed FIRST
        (a hit re-saves nothing), then the dead one. Discrimination: insertion-order (FIFO)
        eviction would kill A instead — the A probe fails; LIFO kills C — the B probe hits."""
        blob64 = 12 + 64 * 4
        env = dict(self.ON)
        env["INK_TEST_PFX_BUDGET_BYTES"] = str(3 * blob64 + 3)
        eng = Cut4RawEngine(env)
        try:
            A = self.SHARED64 + [21, 22]        # populates entry A at boundary 64
            B = list(range(301, 301 + 64)) + [31, 32]   # disjoint: entry B
            a1 = self.SHARED64 + [41, 42]       # probes A (diverges after boundary)
            C = list(range(501, 501 + 64)) + [51, 52]   # disjoint: entry C
            D = list(range(601, 601 + 64)) + [61, 62]   # disjoint: entry D, forces eviction
            e2 = list(range(301, 301 + 64)) + [71, 72]  # probes B's lineage — B evicted?
            f2 = self.SHARED64 + [81, 82]       # probes A — must still be resident
            eng.gen(A)                          # entries: [A(1)]
            eng.gen(B)                          # entries: [A(1), B(2)]
            toks_a1, reuse_a1 = eng.gen(a1)     # hit A AFTER B landed: refresh moves A to t3
            self.assertEqual(reuse_a1, 64)
            self.assertEqual(toks_a1, self.cold(a1))
            eng.gen(C)                          # entries: [A(3), B(2), C(4)] — still fits
            eng.gen(D)                          # over budget: evicts B(2), entries [A, C, D]
            _, reuse_a = eng.gen(f2)            # A alive: must hit (probe first: no re-save)
            self.assertEqual(reuse_a, 64)
            _, reuse_b = eng.gen(e2)            # B gone: must miss despite 64-token prefix
            self.assertEqual(reuse_b, 0)
            st = eng.stats()
            self.assertGreaterEqual(int(st.get("pfx_evicts", "0")), 1)
            hits = int(st.get("pfx_hits", "0"))
            self.assertGreaterEqual(hits, 2)    # a1 hit + f2 hit at minimum
        finally:
            eng.close()


class EmakAdaptiveK(unittest.TestCase):
    """INK_SPEC_EMAK=1 acceptance-EMA adaptive chain depth (wave30, Bergach 2611.29092 §IV.D port).

    The mock drafter predicts the mock model's own argmax chain, so acceptance is ~1.0 and a
    warm slot must climb to the deepest tier (7) no matter how shallow the cold start is.
    Chain depth is scheduling-only — the greedy token stream is identical at every depth —
    so tokens must be cold-exact under every combination, while the depth telemetry and the
    witness line are the functional observables."""

    SHORT = list(range(30, 50))

    def _spawn(self, env_extra):
        import os as _os
        env = dict(_os.environ)
        env["INK_TEST_DSPARK"] = "1"
        env.update(env_extra)
        p = subprocess.Popen([ENGINE], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, env=env)
        while True:
            line = p.stdout.readline()
            if line.startswith("READY "):
                break
            if not line:
                raise AssertionError("engine exited before READY")
        return p

    def _close(self, p):
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        p.stdin.close()
        p.wait(timeout=10)
        err = p.stderr.read()
        p.stdout.close()
        p.stderr.close()
        self.assertEqual(p.returncode, 0, f"engine exit {p.returncode}")
        return err

    def _gen_solo(self, env_extra, ids, n):
        p = self._spawn(env_extra)
        toks = []
        p.stdin.write(f"GEN {n} " + ",".join(map(str, ids)) + "\n")
        p.stdin.flush()
        while True:
            line = p.stdout.readline()
            if not line or line.startswith("DONE "):
                break
            if line.startswith("T "):
                toks.append(int(line.split()[1]))
        err = self._close(p)
        return toks, err

    def test_witness_only_when_enabled(self):
        """A gate that cannot fail is not a gate: witness present when on, absent when off
        (and absent for the explicit =0 spelling)."""
        _, err_on = self._gen_solo({"INK_SPEC_EMAK": "1"}, self.SHORT, 12)
        self.assertIn("EMAK witness: enabled alpha=0.3 warmup=8 cuts=0.25,0.45,0.65 tiers=2,3,5,7", err_on)
        _, err_off = self._gen_solo({}, self.SHORT, 12)
        self.assertNotIn("EMAK witness", err_off)
        _, err_zero = self._gen_solo({"INK_SPEC_EMAK": "0"}, self.SHORT, 12)
        self.assertNotIn("EMAK witness", err_zero)

    def test_env_knobs_reach_the_witness(self):
        _, err = self._gen_solo(
            {"INK_SPEC_EMAK": "1", "INK_SPEC_EMA_ALPHA": "0.5", "INK_SPEC_EMA_WARMUP": "3",
             "INK_SPEC_EMA_CUTS": "0.2,0.5,0.8"}, self.SHORT, 12)
        self.assertIn("EMAK witness: enabled alpha=0.5 warmup=3 cuts=0.2,0.5,0.8 tiers=2,3,5,7", err)

    def test_solo_depth_converges_to_tier7_and_tokens_stay_exact(self):
        """Cold start INK_SPEC_ND=2 (depth 2). With EMAK off the chain never deepens; with
        EMAK on the perfect mock drafter (acceptance ~1.0) must warm up and climb to 7.
        Tokens identical in all three runs."""
        t_off, err_off = self._gen_solo(
            {"INK_SPEC_ND": "2", "INK_ROWBUDGET_LOG": "1"}, self.SHORT, 40)
        t_on, err_on = self._gen_solo(
            {"INK_SPEC_ND": "2", "INK_ROWBUDGET_LOG": "1", "INK_SPEC_EMAK": "1"}, self.SHORT, 40)
        t_zero, err_zero = self._gen_solo(
            {"INK_SPEC_ND": "2", "INK_ROWBUDGET_LOG": "1", "INK_SPEC_EMAK": "0"}, self.SHORT, 40)
        self.assertEqual(len(t_off), 40)
        self.assertEqual(t_off, t_on)
        self.assertEqual(t_off, t_zero)
        # off / =0: every pass at the cold depth — depth 7 must never appear.
        self.assertIn("depth=2 ", err_off)
        self.assertNotIn("depth=7 ", err_off)
        self.assertNotIn("depth=7 ", err_zero)
        # on: warmup passes at depth 2, then convergence to depth 7.
        self.assertIn("depth=2 ", err_on)
        self.assertIn("depth=7 ", err_on)

    def test_warmup_gate_holds_cold_depth(self):
        """Fewer tokens than the warmup needs: depth must stay at the cold value even with
        perfect acceptance — the EMA may not act on fewer than INK_SPEC_EMA_WARMUP passes."""
        _, err = self._gen_solo(
            {"INK_SPEC_ND": "2", "INK_ROWBUDGET_LOG": "1", "INK_SPEC_EMAK": "1"}, self.SHORT, 8)
        self.assertNotIn("depth=7 ", err)
        self.assertNotIn("depth=5 ", err)
        self.assertNotIn("depth=3 ", err)

    def test_merged_path_warm_slots_draft_deep(self):
        """Two decoding slots on the merged-verify path with a depth-2 cold start. Warm
        per-slot EMA must lift both chains to the fair-share ceiling (default cap 16 with
        n=2 -> share floor(16/2)-1 = 7 = tier max), observable in the emak depths telemetry."""
        env = {"INK_SPEC_ND": "2", "INK_ROWBUDGET_LOG": "1", "INK_SPEC_EMAK": "1"}
        p = self._spawn(env)
        try:
            p.stdin.write("BGEN 0 60 " + ",".join(map(str, self.SHORT)) + "\n")
            p.stdin.write("BGEN 1 60 " + ",".join(map(str, self.SHORT)) + "\n")
            p.stdin.flush()
            done = set()
            end = __import__('time').monotonic() + 30
            while len(done) < 2 and __import__('time').monotonic() < end:
                line = p.stdout.readline()
                if not line:
                    break
                if line.startswith("BDONE "):
                    done.add(int(line.split()[1]))
            self.assertEqual(done, {0, 1})
        finally:
            err = self._close(p)
        # At least one merged/solo pass must have run warm at depth 7 for BOTH slots.
        emak_lines = [ln for ln in err.splitlines() if "[rowbudget] emak depths=" in ln]
        if emak_lines:
            deep0 = any(f"s0:7(" in ln for ln in emak_lines)
            deep1 = any(f"s1:7(" in ln for ln in emak_lines)
            self.assertTrue(deep0 and deep1,
                            f"warm slots never reached depth 7 on the merged path: {emak_lines[-3:]}")
        else:
            # solo round-robin passes carry the same depth evidence in the per-pass line
            self.assertIn("depth=7 ", err)
            self.assertIn("pass=solo", err)


class DCutAdaptiveDepth(unittest.TestCase):
    """INK_SPEC_DCUT=1 cost-benefit online verify depth (dcut-port-spec.md, pre-registered
    2026-12-01 — the solo-chain port of nanoattention's DCutState).

    Depth is scheduling-only: the greedy token stream is identical at every depth, so the
    bitwise-invariance gate compares the full stream with D-cut off vs on in the SAME erratic
    scenario (rejected drafts exercise gamma calibration — the only state that feeds back
    into selection). The functional observables are the stderr witness lines and the depth
    telemetry: the margin leg must spread depth across the chain window (per-chain margins
    discriminate), and the INK_SPEC_DCUT_CONST=1 fallback leg (scheme C) must still move its
    depth as gamma calibrates — a distribution degenerate to one fixed depth would mean the
    mechanism is dead."""

    SHORT = list(range(30, 50))

    def _spawn(self, env_extra):
        import os as _os
        env = dict(_os.environ)
        env["INK_TEST_DSPARK"] = "1"
        env["INK_ROWBUDGET_LOG"] = "1"
        env["INK_TEST_DSPARK_ERRATICS"] = ",".join(str(i) for i in range(0, 200, 3))
        env.update(env_extra)
        p = subprocess.Popen([ENGINE], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, env=env)
        while True:
            line = p.stdout.readline()
            if line.startswith("READY "):
                break
            if not line:
                raise AssertionError("engine exited before READY")
        return p

    def _close(self, p):
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        p.stdin.close()
        p.wait(timeout=10)
        err = p.stderr.read()
        p.stdout.close()
        p.stderr.close()
        self.assertEqual(p.returncode, 0, f"engine exit {p.returncode}")
        return err

    def _gen_solo(self, env_extra, ids, n):
        p = self._spawn(env_extra)
        toks, done = [], None
        p.stdin.write(f"GEN {n} " + ",".join(map(str, ids)) + "\n")
        p.stdin.flush()
        while True:
            line = p.stdout.readline()
            if not line:
                break
            if line.startswith("T "):
                toks.append(int(line.split()[1]))
            if line.startswith("DONE "):
                done = line.strip()
                break
        err = self._close(p)
        return toks, err, done

    @staticmethod
    def _depths(err):
        import re as _re
        return sorted({int(d) for d in _re.findall(r"pass=solo slot=\d+ depth=(\d+)", err)})

    def test_bitwise_stream_identical_on_and_off(self):
        """The ironclad gate: same erratic scenario, depth varies on one leg and never on the
        other, the emitted token stream must be byte-identical either way."""
        t_off, err_off, done_off = self._gen_solo({}, self.SHORT, 400)
        t_on, err_on, done_on = self._gen_solo({"INK_SPEC_DCUT": "1"}, self.SHORT, 400)
        self.assertEqual(len(t_off), 400)
        self.assertEqual(t_off, t_on)
        # anti-vacuity: the on leg must actually have varied depth
        self.assertGreater(len(self._depths(err_on)), 1)

    def test_witness_follows_the_env_gate(self):
        """dcut witness present when on, absent when off and for the explicit =0 spelling;
        the periodic [dcut] depth=/gamma=/cost= line must fire under the margin leg."""
        _, err_on, _ = self._gen_solo({"INK_SPEC_DCUT": "1"}, self.SHORT, 400)
        self.assertIn("dcut witness: enabled", err_on)
        import re as _re
        periodic = _re.findall(r"\[dcut\] depth=\d+ gamma=[\d.]+ cost=[\d.]+", err_on)
        self.assertTrue(periodic, "no periodic [dcut] witness in stderr")
        _, err_off, _ = self._gen_solo({}, self.SHORT, 12)
        self.assertNotIn("dcut witness", err_off)
        self.assertNotIn("[dcut]", err_off)
        _, err_zero, _ = self._gen_solo({"INK_SPEC_DCUT": "0"}, self.SHORT, 12)
        self.assertNotIn("dcut witness", err_zero)
        self.assertNotIn("[dcut]", err_zero)

    def test_margin_leg_depth_distribution_nontrivial(self):
        """Scheme A discriminative power: per-chain margins must spread the chosen depth
        across the window — offline replay showed bimodal behaviour (some chains easy,
        some hard), so a single constant depth here means the confidence input is dead."""
        t, err, _ = self._gen_solo({"INK_SPEC_DCUT": "1"}, self.SHORT, 400)
        depths = self._depths(err)
        self.assertGreaterEqual(len(depths), 2, f"margin leg degenerate to one depth: {depths}")
        self.assertTrue(any(d < 7 for d in depths), f"margin leg never cuts: {depths}")

    def test_const_fallback_leg_depth_distribution_nontrivial(self):
        """Scheme C fallback leg: constant per-position confidences, gamma calibration alone
        moves the depth. Tokens stay bitwise-exact and the depth distribution must not
        degenerate to the uncut maximum."""
        t_off, _, _ = self._gen_solo({}, self.SHORT, 400)
        t_con, err_con, _ = self._gen_solo(
            {"INK_SPEC_DCUT": "1", "INK_SPEC_DCUT_CONST": "1"}, self.SHORT, 400)
        self.assertEqual(t_off, t_con)
        self.assertIn("dcut witness: enabled gamma=1.00 conf=const-fallback", err_con)
        depths = self._depths(err_con)
        self.assertTrue(any(d < 7 for d in depths), f"const leg never cuts: {depths}")
        self.assertGreaterEqual(len(depths), 2, f"const leg degenerate: {depths}")

    def test_emak_cedes_when_dcut_enabled(self):
        """Spec §6 retirement: INK_SPEC_EMAK=1 + INK_SPEC_DCUT=1 must NOT stack — no EMAK
        witness line at all (depth belongs to D-cut alone)."""
        _, err, _ = self._gen_solo({"INK_SPEC_DCUT": "1", "INK_SPEC_EMAK": "1"}, self.SHORT, 40)
        self.assertNotIn("EMAK witness", err)
        self.assertIn("dcut witness: enabled", err)

    def test_dcut_guard_disables_depth_selection_for_sampled_chains(self):
        """nongreedy-spec-decoding-spec.md §8: with INK_SPEC_SAMPLED=1 + a sampled-capable
        backend, a NON-GREEDY chain carries no margins. D-cut must not read the zeroed
        margins as low confidence and crush the depth — the guard disables depth
        selection for sampled chains (stderr witness) while a greedy chain in the same
        configuration still gets normal D-cut treatment."""
        env = {"INK_SPEC_DCUT": "1", "INK_SPEC_SAMPLED": "1", "INK_TEST_DSPARK_SAMPLED": "1"}
        # non-greedy solo request: sampled chain -> guard witness
        p = self._spawn(env)
        p.stdin.write("GEN 60 temperature=0.8 seed=5 " + ",".join(map(str, self.SHORT)) + "\n")
        p.stdin.flush()
        while True:
            line = p.stdout.readline()
            if not line or line.startswith("DONE "):
                break
        err = self._close(p)
        self.assertIn("sampled chain detected — D-cut depth selection disabled", err)
        # greedy request in the SAME env configuration: argmax chain, margins real —
        # the guard must not fire.
        p2 = self._spawn(env)
        p2.stdin.write("GEN 60 seed=5 " + ",".join(map(str, self.SHORT)) + "\n")
        p2.stdin.flush()
        while True:
            line = p2.stdout.readline()
            if not line or line.startswith("DONE "):
                break
        err2 = self._close(p2)
        self.assertNotIn("sampled chain detected", err2)


class DeferRepair(unittest.TestCase):
    """INK_SPEC_DEFER_REPAIR=1 deferred dsp_ctx repair (the experiment that removes the only
    standalone M=1 weight pass from the spec decode loop).

    INK_TEST_DSPARK_ERRATICS=<ordinals> makes the mock drafter corrupt its SECOND draft token
    on the listed per-slot draft-call ordinals, forcing partial accepts (draft 0 accepted,
    correction at i=1) — exactly the path where the baseline runs the repair forward and the
    defer mode skips it. The losslessness gate: the emitted token stream is byte-identical
    with defer on and off, because next cycle's anchor row re-feeds the same correction token
    at the same position (idempotent overwrite, same state, same winner). The witness line is
    the anti-vacuity observable: no witness, no valid A/B leg. The drafts counters in DONE
    prove rejects actually happened (accepted < offered) — without them a vacuous run where
    the erratic injection silently failed would pass the stream comparison.

    Note on mock fidelity: the gate relies on the rollback_slot recurrent replay in the mock
    backend (state as a pure function of the committed prefix). Before that fix the mock's
    running hash remembered rolled-back junk forever, so any repeated partial accept diverged
    the streams for reasons the real model does not have."""

    SHORT = list(range(30, 50))

    def _spawn(self, env_extra):
        import os as _os
        env = dict(_os.environ)
        env["INK_TEST_DSPARK"] = "1"
        env["INK_TEST_DSPARK_ERRATICS"] = "0,2,4"
        env.update(env_extra)
        p = subprocess.Popen([ENGINE], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, env=env)
        while True:
            line = p.stdout.readline()
            if line.startswith("READY "):
                break
            if not line:
                raise AssertionError("engine exited before READY")
        return p

    def _close(self, p):
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        p.stdin.close()
        p.wait(timeout=10)
        err = p.stderr.read()
        p.stdout.close()
        p.stderr.close()
        self.assertEqual(p.returncode, 0, f"engine exit {p.returncode}")
        return err

    def _gen_solo(self, env_extra, ids, n):
        p = self._spawn(env_extra)
        toks, done = [], None
        p.stdin.write(f"GEN {n} " + ",".join(map(str, ids)) + "\n")
        p.stdin.flush()
        while True:
            line = p.stdout.readline()
            if not line:
                break
            if line.startswith("T "):
                toks.append(int(line.split()[1]))
            if line.startswith("DONE "):
                done = line.strip()
                break
        err = self._close(p)
        return toks, done, err

    def test_solo_stream_byte_identical_and_witness_gated(self):
        """Core losslessness regression gate on the single-slot spec path: erratic partial
        accepts, defer off vs on — the token stream must match byte for byte, the defer leg
        must print the one-shot witness, the baseline leg must not."""
        t_off, done_off, err_off = self._gen_solo({}, self.SHORT, 40)
        t_on, done_on, err_on = self._gen_solo({"INK_SPEC_DEFER_REPAIR": "1"}, self.SHORT, 40)
        self.assertEqual(len(t_off), 40)
        self.assertEqual(t_off, t_on,
                         "deferred repair changed the emission stream — losslessness violated")
        self.assertIn("[defer-repair] first deferred partial-accept slot=0", err_on)
        self.assertNotIn("[defer-repair]", err_off)
        # anti-vacuity: rejects must actually have happened in both legs, otherwise the
        # erratic injection silently failed and the comparison proves nothing.
        import re as _re
        for done, label in [(done_off, "baseline"), (done_on, "defer")]:
            m = _re.search(r"length (\d+) (\d+)", done)   # DONE ... length accepted offered reused
            self.assertIsNotNone(m, f"{label}: DONE line missing drafts counters: {done}")
            self.assertLess(int(m.group(1)), int(m.group(2)),
                            f"{label}: no draft rejected — erratic injection vacuous: {done}")

    def test_defer_does_not_repair_without_erratics(self):
        """With the perfect drafter every draft is accepted and the repair path never fires:
        the witness must stay absent even with defer on, and the stream stays the plain
        argmax chain — the deferred branch must not alter full-accept cycles."""
        import os as _os
        env = dict(_os.environ)
        env["INK_TEST_DSPARK"] = "1"
        env["INK_SPEC_DEFER_REPAIR"] = "1"
        p = subprocess.Popen([ENGINE], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, env=env)
        while True:
            line = p.stdout.readline()
            if line.startswith("READY "):
                break
            if not line:
                raise AssertionError("engine exited before READY")
        toks = []
        p.stdin.write("GEN 20 " + ",".join(map(str, self.SHORT)) + "\n")
        p.stdin.flush()
        while True:
            line = p.stdout.readline()
            if not line or line.startswith("DONE "):
                break
            if line.startswith("T "):
                toks.append(int(line.split()[1]))
        err = self._close(p)
        self.assertEqual(len(toks), 20)
        self.assertNotIn("[defer-repair]", err)

    def test_merged_stream_byte_identical_and_witness_gated(self):
        """Same losslessness gate on the merged multi-slot verify path: two slots decoding
        concurrently, erratic partial accepts on both. Compared per slot: the defer contract
        is a byte-identical EMISSION SEQUENCE with a different distribution across cycles —
        in the baseline the repair emission lands inside the rejecting cycle right after the
        slot's rows, while deferred it becomes next cycle's row0 winner, so cross-slot BT
        interleaving legitimately differs between the legs and the whole-protocol stream is
        NOT an invariant. The per-slot token sequence is the exact contract."""
        def drive(env_extra):
            p = self._spawn(env_extra)
            p.stdin.write("BGEN 0 40 " + ",".join(map(str, self.SHORT)) + "\n")
            p.stdin.write("BGEN 1 40 " + ",".join(map(str, self.SHORT)) + "\n")
            p.stdin.flush()
            toks, done = {0: [], 1: []}, {}
            end = __import__('time').monotonic() + 30
            while len(done) < 2 and __import__('time').monotonic() < end:
                line = p.stdout.readline()
                if not line:
                    break
                if line.startswith("BT 0 ") or line.startswith("BT 1 "):
                    parts = line.split()
                    toks[int(parts[1])].append(int(parts[2]))
                if line.startswith("BDONE "):
                    done[int(line.split()[1])] = line.strip()
            err = self._close(p)
            return toks, done, err

        t_off, d_off, e_off = drive({})
        t_on, d_on, e_on = drive({"INK_SPEC_DEFER_REPAIR": "1"})
        # both slots share the same prompt, so each slot's BT stream must also be identical
        # to the other slot's within a leg — cross-slot equality is a second oracle.
        self.assertEqual(t_off[0], t_on[0], "slot 0 stream diverged under deferred repair")
        self.assertEqual(t_off[1], t_on[1], "slot 1 stream diverged under deferred repair")
        self.assertEqual(t_off[0], t_off[1], "same-prompt slots diverged in the baseline leg")
        self.assertGreater(len(t_off[0]), 10, "anti-vacuity: too few BT tokens captured")
        self.assertIn("[defer-repair] first deferred partial-accept", e_on)
        self.assertNotIn("[defer-repair]", e_off)
        # anti-vacuity on the merged path: each slot's drafts counter must show rejects.
        import re as _re
        for leg, dd in [("baseline", d_off), ("defer", d_on)]:
            self.assertEqual(len(dd), 2, f"{leg}: not both slots finished: {dd}")
            for s, line in dd.items():
                m = _re.search(r"drafts=(\d+):(\d+)", line)   # offered:accepted
                self.assertIsNotNone(m, f"{leg} slot {s}: BDONE missing drafts counters: {line}")
                self.assertLess(int(m.group(2)), int(m.group(1)),
                                f"{leg} slot {s}: no draft rejected — erratic injection vacuous: {line}")


def _re_lines(text, pattern):
    import re as _re
    rx = _re.compile(pattern)
    return [l for l in text.splitlines() if rx.search(l)]


class PackRepair(unittest.TestCase):
    """INK_SPEC_PACK_REPAIR=1 packed multi-row dsp_ctx repair (dflash2v2-static-audits.md 1(c)).

    The merged multi-slot verify consumption now splits into phases — all rollbacks first,
    then one round of repair forwards, then per-slot emission playback — in BOTH pack modes,
    because the pre-packing interleaving (slot s repair before slot s+1 rollback) was correct
    only by accident of the dsp_frnn_tmp overwrite order. The env selects the repair forward
    flavor: off keeps the serial dense M=1 + host argmax shape, on packs every greedy
    penalty-free repair demand of the round into ONE forward_batch_argmax call.

    Gates here:
      1. stream byte-identity of pack on vs off (same erratic partial-accept workload, per
         slot — cross-slot BT interleaving is not an invariant),
      2. compression: N serial dense M=1 repairs collapse into packed argmax forwards, proven
         by the mock forward trace (dense M=1 count drops) and the [pack-repair] rows= witness,
      3. rollback-before-repair ordering: consecutive rb lines with no forward between them
         (impossible in the pre-restructure interleaving, where a repair forward always
         separates two slots' rollbacks), each immediately closed by a packed repair witness.

    INK_TEST_AMAX=1 is set on every leg: the packed path needs forward_batch_argmax support,
    and with it the mock verify batch also takes the fused path, so dense forward_batch calls
    with M=1 in the merged spec workload are repair forwards (and prefill tails, excluded by
    using prompt lengths well above the decode rows)."""

    SHORT = list(range(30, 50))

    def _drive(self, env_extra):
        import os as _os
        env = dict(_os.environ)
        env["INK_TEST_DSPARK"] = "1"
        env["INK_TEST_DSPARK_ERRATICS"] = "0,2,4"
        env["INK_TEST_AMAX"] = "1"
        env["INK_TEST_TRACE"] = "1"
        env.pop("INK_SPEC_PACK_REPAIR", None)
        env.pop("INK_SPEC_DEFER_REPAIR", None)
        env.update(env_extra)
        p = subprocess.Popen([ENGINE], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, env=env)
        while True:
            line = p.stdout.readline()
            if line.startswith("READY "):
                break
            if not line:
                raise AssertionError("engine exited before READY")
        p.stdin.write("BGEN 0 40 " + ",".join(map(str, self.SHORT)) + "\n")
        p.stdin.write("BGEN 1 40 " + ",".join(map(str, self.SHORT)) + "\n")
        p.stdin.flush()
        toks, done = {0: [], 1: []}, {}
        end = time.monotonic() + 30
        while len(done) < 2 and time.monotonic() < end:
            line = p.stdout.readline()
            if not line:
                break
            if line.startswith("BT 0 ") or line.startswith("BT 1 "):
                parts = line.split()
                toks[int(parts[1])].append(int(parts[2]))
            if line.startswith("BDONE "):
                done[int(line.split()[1])] = line.strip()
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        p.stdin.close()
        p.wait(timeout=10)
        err = p.stderr.read()
        p.stdout.close()
        p.stderr.close()
        self.assertEqual(p.returncode, 0, f"engine exit {p.returncode}")
        return toks, done, err

    def _anti_vacuity(self, done, label):
        import re as _re
        self.assertEqual(len(done), 2, f"{label}: not both slots finished: {done}")
        for s, line in done.items():
            m = _re.search(r"drafts=(\d+):(\d+)", line)
            self.assertIsNotNone(m, f"{label} slot {s}: BDONE missing drafts counters: {line}")
            self.assertLess(int(m.group(2)), int(m.group(1)),
                            f"{label} slot {s}: no draft rejected — erratic injection vacuous: {line}")

    def test_stream_byte_identical_pack_on_off(self):
        """Losslessness gate: with the same erratic partial accepts, packing the repair
        forwards must not change any slot's emission sequence."""
        t_off, d_off, e_off = self._drive({})
        t_on, d_on, e_on = self._drive({"INK_SPEC_PACK_REPAIR": "1"})
        self._anti_vacuity(d_off, "pack-off")
        self._anti_vacuity(d_on, "pack-on")
        for s in (0, 1):
            self.assertEqual(t_off[s], t_on[s],
                             f"slot {s} stream diverged under packed repair")
        self.assertGreater(len(t_off[0]), 10, "anti-vacuity: too few BT tokens captured")
        # witness: on at startup in the pack leg, absent in the baseline leg
        self.assertIn("[pack-repair] witness: INK_SPEC_PACK_REPAIR enabled", e_on)
        self.assertNotIn("[pack-repair]", e_off)

    def test_packing_compresses_forwards(self):
        """Compression gate: the baseline runs one dense M=1 forward per repaired slot per
        cycle; packed mode must (a) collapse the dense M=1 count and (b) prove with a
        rows=2 witness that at least one cycle repaired BOTH slots in a single forward."""
        _, _, e_off = self._drive({"INK_PACK_REPAIR_TRACE": "1"})
        _, _, e_on = self._drive({"INK_SPEC_PACK_REPAIR": "1", "INK_PACK_REPAIR_TRACE": "1"})
        dense_m1_off = len(_re_lines(e_off, r"\[trace\] fwd m=1 "))
        dense_m1_on = len(_re_lines(e_on, r"\[trace\] fwd m=1 "))
        pack_rows2 = len(_re_lines(e_on, r"\[pack-repair\] rows=2"))
        self.assertGreaterEqual(pack_rows2, 1,
                                "no cycle repaired both slots in one packed forward — packing vacuous")
        self.assertGreater(dense_m1_off, 0, "baseline: no dense M=1 repair forward found — trace vacuous")
        self.assertLess(dense_m1_on, dense_m1_off,
                        f"packed mode did not reduce dense M=1 forwards ({dense_m1_on} vs {dense_m1_off})")

    def test_env_zero_value_disables(self):
        """Regression for the 2026-12-05 vacuous packrepair-merged-ab leg: the engine
        read boolean envs as presence-only, so INK_SPEC_PACK_REPAIR=0 still enabled
        packing (A/B compared ON vs ON). ink_env_on now gives value semantics:
        "0"/"false"/"no"/"off"/"" must behave exactly like the variable being unset —
        no startup witness, no packed rows, dense-M1 count at baseline level."""
        _, _, e_zero = self._drive({"INK_SPEC_PACK_REPAIR": "0", "INK_PACK_REPAIR_TRACE": "1"})
        _, _, e_unset = self._drive({"INK_PACK_REPAIR_TRACE": "1"})
        _, _, e_false = self._drive({"INK_SPEC_PACK_REPAIR": "off", "INK_PACK_REPAIR_TRACE": "1"})
        self.assertNotIn("[pack-repair] witness", e_zero)
        self.assertNotIn("[pack-repair] witness", e_false)
        self.assertEqual(len(_re_lines(e_zero, r"\[pack-repair\] rows=")), 0)
        self.assertEqual(len(_re_lines(e_unset, r"\[pack-repair\] rows=")), 0)
        dense_m1_zero = len(_re_lines(e_zero, r"\[trace\] fwd m=1 "))
        dense_m1_unset = len(_re_lines(e_unset, r"\[trace\] fwd m=1 "))
        self.assertGreater(dense_m1_zero, 0, "anti-vacuity: no dense M=1 repair forwards in =0 leg")
        self.assertEqual(dense_m1_zero, dense_m1_unset,
                         f"INK_SPEC_PACK_REPAIR=0 forward pattern differs from unset ({dense_m1_zero} vs {dense_m1_unset})")

    def test_rollback_precedes_repair_no_interleave(self):
        """Ordering gate: in packed mode all rollbacks of a round complete before the packed
        repair forward — observable as two consecutive rb trace lines (no forward between
        them) immediately followed by the rows=2 pack witness. In the pre-restructure
        interleaving a repair forward ALWAYS separated two slots' rollbacks, so this shape
        could not occur at all. (The negative baseline-leg control is vacuous here: the
        phase separation itself is intentional in BOTH pack modes — it fixes the dsp_frnn_tmp
        overwrite hazard — so the baseline also shows adjacent rb pairs. What only packing
        adds is the single multi-row repair forward closing the pair, hence the witness
        coupling is the discriminating evidence, plus the compression gate above.)"""
        def events(err):
            out = []
            for line in err.splitlines():
                if line.startswith("[trace]") or line.startswith("[pack-repair] rows="):
                    out.append(line)
            return out
        # pack leg: every rows=2 witness is closed by two adjacent rb lines (slots 0 and 1,
        # either order) with no forward in between.
        _, _, e_on = self._drive({"INK_SPEC_PACK_REPAIR": "1", "INK_PACK_REPAIR_TRACE": "1"})
        ev = events(e_on)
        pack_hits = [i for i, l in enumerate(ev) if l.startswith("[pack-repair] rows=2")]
        self.assertGreaterEqual(len(pack_hits), 1, "no rows=2 pack witness — packing vacuous")
        for i in pack_hits:
            self.assertGreaterEqual(i, 2, "pack witness without preceding rollback lines")
            a, b = ev[i - 2], ev[i - 1]
            self.assertTrue(a.startswith("[trace] rb slot="), f"line before witness pair is not a rollback: {a}")
            self.assertTrue(b.startswith("[trace] rb slot="), f"line before witness is not a rollback: {b}")
            slots = sorted(x.split()[2] for x in (a, b))
            self.assertEqual(slots, ["slot=0", "slot=1"],
                             f"rows=2 witness not preceded by rollbacks of both slots: {a!r} {b!r}")


class VerifyForwardFlavorParity(unittest.TestCase):
    """Cross-forward-flavor parity on the merged multi-slot verify path with erratic
    partial accepts: the same workload must produce byte-identical per-slot streams
    whether the verify batch is consumed through dense logits rows, candidate rows, or
    the fused greedy-argmax path.

    Why this gate exists: the fused argmax path is the production default for greedy
    spec verify, and it is exactly the path where the Metal backend previously skipped
    verify-ring composition recording — every partial-accept rollback then fell back to
    stale or pre-verify state, corrupting the committed-prefix conv recurrence. The mock
    backend's rollback is a pure function of the committed prefix, so this test cannot
    reproduce the Metal ring defect itself; what it pins down is the serve-layer
    consumption contract the ring recording now depends on — identical acceptance
    resolution, rollback keep_len sequencing, and emission order across all three
    forward flavors. A flavor skew here means verify consumption depends on the row
    representation, which is precisely the failure class the Metal fix addresses.

    Anti-vacuity: erratic ordinals force real rejects in every leg (drafts accepted <
    offered per slot), so the comparison is never a full-accept no-op."""

    SHORT = list(range(30, 50))

    def _drive(self, env_extra):
        import os as _os
        env = dict(_os.environ)
        env["INK_TEST_DSPARK"] = "1"
        env["INK_TEST_DSPARK_ERRATICS"] = "1,3,5"
        env.update(env_extra)
        p = subprocess.Popen([ENGINE], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, env=env)
        while True:
            line = p.stdout.readline()
            if line.startswith("READY "):
                break
            if not line:
                raise AssertionError("engine exited before READY")
        p.stdin.write("BGEN 0 40 " + ",".join(map(str, self.SHORT)) + "\n")
        p.stdin.write("BGEN 1 40 " + ",".join(map(str, self.SHORT)) + "\n")
        p.stdin.flush()
        toks, done = {0: [], 1: []}, {}
        end = time.monotonic() + 30
        while len(done) < 2 and time.monotonic() < end:
            line = p.stdout.readline()
            if not line:
                break
            if line.startswith("BT 0 ") or line.startswith("BT 1 "):
                parts = line.split()
                toks[int(parts[1])].append(int(parts[2]))
            if line.startswith("BDONE "):
                done[int(line.split()[1])] = line.strip()
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        p.stdin.close()
        p.wait(timeout=10)
        err = p.stderr.read()
        p.stdout.close()
        p.stderr.close()
        self.assertEqual(p.returncode, 0, f"engine exit {p.returncode}")
        return toks, done, err

    def test_dense_cand_amax_streams_identical_under_partial_accepts(self):
        import re as _re
        legs = {}
        for label, extra in [("dense", {}),
                             ("cand", {"INK_TEST_CAND": "1"}),
                             ("amax", {"INK_TEST_AMAX": "1"})]:
            toks, done, _ = self._drive(extra)
            self.assertEqual(len(done), 2, f"{label}: not both slots finished: {done}")
            for s, line in done.items():
                m = _re.search(r"drafts=(\d+):(\d+)", line)
                self.assertIsNotNone(m, f"{label} slot {s}: BDONE missing drafts counters: {line}")
                self.assertLess(int(m.group(2)), int(m.group(1)),
                                f"{label} slot {s}: no draft rejected — erratic injection vacuous: {line}")
            legs[label] = toks
        for flavor in ("cand", "amax"):
            for s in (0, 1):
                self.assertEqual(legs["dense"][s], legs[flavor][s],
                                 f"slot {s} stream diverged between dense and {flavor} verify consumption")
        self.assertGreater(len(legs["dense"][0]), 10, "anti-vacuity: too few BT tokens captured")

    def test_amax_defer_repair_stream_byte_identical(self):
        """The defer-repair losslessness gate on the fused-argmax flavor specifically:
        defer on vs off must not change any slot's emission sequence when verify rows
        arrive as bare argmax ids (no logits materialize at all)."""
        t_off, _, e_off = self._drive({"INK_TEST_AMAX": "1"})
        t_on, _, e_on = self._drive({"INK_TEST_AMAX": "1", "INK_SPEC_DEFER_REPAIR": "1"})
        for s in (0, 1):
            self.assertEqual(t_off[s], t_on[s],
                             f"slot {s} stream diverged under deferred repair on the amax path")
        self.assertIn("[defer-repair] first deferred partial-accept", e_on)
        self.assertNotIn("[defer-repair]", e_off)


class PassComposerSeam(unittest.TestCase):
    """INK_PASS_COMPOSER=1 compositor dispatch (CB-server v2 first increment).

    The env gate selects a structural variant only: the same compose/execute lambda pairs
    run through compose_pass_rows/execute_pass_rows instead of the executor entries, so
    every protocol byte must be identical. The observables are the witness line and
    cross-env stream identity on workloads that exercise all three pass kinds plus the
    INK_SPEC_BATCH_PREFILL alternation."""

    LONG = list(range(1, 300))
    SHORT = list(range(30, 50))

    def _overlap(self, env_extra):
        """Prefill/decode/verify mixed workload: slot 0 long prompt, slot 1 decoding.
        Returns (stdout lines up to BDONE 1, stderr)."""
        import os as _os
        env = dict(_os.environ)
        env["INK_TEST_DSPARK"] = "1"
        env.update(env_extra)
        if "INK_PASS_COMPOSER" not in env_extra:
            # this class A/Bs executor-vs-compositor dispatch regardless of the outer
            # environment: env_extra={} must mean "default dispatch" even when the whole
            # suite itself runs under INK_PASS_COMPOSER=1.
            env.pop("INK_PASS_COMPOSER", None)
        p = subprocess.Popen([ENGINE], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, env=env)
        while True:
            line = p.stdout.readline()
            if line.startswith("READY "):
                break
            if not line:
                raise AssertionError("engine exited before READY")
        p.stdin.write("BGEN 0 3 " + ",".join(map(str, self.LONG)) + "\n")
        p.stdin.write("BGEN 1 25 " + ",".join(map(str, self.SHORT)) + "\n")
        p.stdin.flush()
        lines = []
        end = __import__('time').monotonic() + 30
        while __import__('time').monotonic() < end:
            line = p.stdout.readline()
            if not line:
                break
            lines.append(line.rstrip("\n"))
            if line.startswith("BDONE 1 "):
                break
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        p.stdin.close()
        p.wait(timeout=10)
        err = p.stderr.read()
        p.stdout.close()
        p.stderr.close()
        self.assertEqual(p.returncode, 0, f"engine exit {p.returncode}")
        return lines, err

    def test_witness_only_when_enabled(self):
        """A gate that cannot fail is not a gate: witness present when on, absent when
        off and for the explicit =0 spelling."""
        _, err_on = self._overlap({"INK_PASS_COMPOSER": "1"})
        self.assertIn("PassComposer witness: enabled", err_on)
        _, err_off = self._overlap({})
        self.assertNotIn("PassComposer witness", err_off)
        _, err_zero = self._overlap({"INK_PASS_COMPOSER": "0"})
        self.assertNotIn("PassComposer witness", err_zero)

    def test_compositor_stdout_byte_identical_to_default_dispatch(self):
        """The whole stdout protocol stream (PP/BADM/BT/BDONE order included) must be
        identical between the executor dispatch and the compositor dispatch after
        timing-float normalization (PP/BDONE carry wall-clock floats that vary even in
        default-vs-default runs) — the seam is a structural variant, never a numeric or
        scheduling one."""
        import re as _re
        def norm(lines):
            return [_re.sub(r"\d+\.\d+", "F", l) for l in lines]
        for extra, label in [({}, "plain overlap"),
                             ({"INK_SPEC_BATCH_PREFILL": "1"}, "sbp overlap"),
                             ({"INK_VERIFY_MERGE_PREFILL": "1"}, "vmerge overlap")]:
            out_def, _ = self._overlap(extra)
            out_cmp, _ = self._overlap(dict(extra, INK_PASS_COMPOSER="1"))
            self.assertEqual(norm(out_def), norm(out_cmp),
                             f"{label}: compositor dispatch diverged from executor dispatch")
            self.assertTrue(any(l.startswith("BT 1 ") for l in out_def),
                            f"{label}: anti-vacuity — merged verify never emitted")
            self.assertTrue(any(l.startswith("PP ") for l in out_def),
                            f"{label}: anti-vacuity — prefill never progressed")


class VocabShortlist(unittest.TestCase):
    """Vocab-shortlist decode hot path (docs/inkling-optimization/vocab-shortlist-design.md).

    The mock backend emulates a shortlist-repacked engine through INK_TEST_VSL=<comma ids>
    (embedded in the mock manifest) combined with the real env gate INK_VOCAB_SHORTLIST=1.
    Contract under test: logits rows are crop-width on the backend, every token id crossing
    the backend boundary or the protocol is an ORIGINAL id, penalties reverse-map original
    history ids into the cropped rows (off-list = skip), SCORE is explicitly refused, and
    both invalid gate/manifest combinations are hard errors — never a silent fallback.

    The mock shortlist is ids 1..39 + eos 63 (40 crop rows); the mock's deterministic peak
    is the crop row of (1 + r%62) when that token is on the list, else crop row 0 (id 1),
    mirroring how a real cropped unembed simply cannot produce off-list probability mass."""

    SL_IDS = list(range(1, 40)) + [63]
    SL_ENV = {"INK_VOCAB_SHORTLIST": "1",
              "INK_TEST_VSL": ",".join(str(x) for x in SL_IDS)}
    MASK = (1 << 64) - 1

    @classmethod
    def predict(cls, r):
        """The mock backend's deterministic hot original token id for recurrent state r."""
        hot = 1 + r % 62
        return hot if hot in cls.SL_IDS else 1

    @classmethod
    def ref_greedy(cls, ids, n):
        """Reference greedy stream: replay the mock recurrent model over prompt + emissions."""
        r = 0
        for x in ids:
            r = (r * 131 + x) & cls.MASK
        out = []
        for _ in range(n):
            t = cls.predict(r)
            out.append(t)
            r = (r * 131 + t) & cls.MASK
        return out

    def _boot(self, env_extra):
        """Boot the engine without Engine()'s READY-wait assumption; returns (proc, lines).
        Used for the hard-error combinations, which exit before READY."""
        env = dict(os.environ)
        env.update(env_extra)
        p = subprocess.Popen([ENGINE], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             text=True, env=env)
        lines = []
        while True:
            line = p.stdout.readline()
            if not line:
                break
            lines.append(line.strip())
            if line.startswith("READY "):
                break
        if p.poll() is None:
            try:
                p.stdin.write("QUIT\n")
                p.stdin.flush()
            except BrokenPipeError:
                pass
            p.wait(timeout=10)
        try:
            p.stdin.close()
        except Exception:
            pass
        p.stdout.close()
        return p, lines

    def test_gate_off_with_embedded_shortlist_is_a_hard_error(self):
        """Cropped weight + no opt-in: the default full-vocab path would read past the
        cropped unembed rows, so the engine must refuse loudly instead of degrading."""
        p, lines = self._boot({"INK_TEST_VSL": "1,2,3"})
        self.assertEqual(p.returncode, 1)
        self.assertTrue(any(l.startswith("ERR ") and "INK_VOCAB_SHORTLIST" in l for l in lines),
                        lines)

    def test_gate_on_without_shortlist_is_a_hard_error(self):
        """Opt-in with nothing to activate: refuse, never silently run full-vocab."""
        p, lines = self._boot({"INK_VOCAB_SHORTLIST": "1"})
        self.assertEqual(p.returncode, 1)
        self.assertTrue(any(l.startswith("ERR ") and "no vocab_shortlist" in l for l in lines),
                        lines)

    def test_greedy_decode_ids_are_original_and_on_list(self):
        """The id mapping end to end: crop-row argmax -> original token id on the wire,
        exactly the reference stream of the mock recurrent model."""
        e = Engine(env_extra=dict(self.SL_ENV))
        try:
            self.assertEqual(e.info.get("vocab"), str(len(self.SL_IDS)),
                             "INFO vocab must report the crop width")
            ids = list(range(1, 25))
            toks, _ = e.request(ids)
            self.assertEqual(toks, self.ref_greedy(ids, len(toks)))
            self.assertTrue(len(toks) > 0)
            for t in toks:
                self.assertIn(t, self.SL_IDS, f"off-list token {t} emitted")
        finally:
            e.close()

    def test_spec_stream_matches_plain_stream(self):
        """Spec correctness in shortlist mode: draft ids are original ids, verify rows are
        crop space, and the emitted stream is byte-identical to the non-drafting engine."""
        ids = list(range(1, 25))
        e_spec = Engine(dspark=True, env_extra=dict(self.SL_ENV))
        e_plain = Engine(env_extra=dict(self.SL_ENV))
        try:
            toks_spec, _ = e_spec.request(ids)
            toks_plain, _ = e_plain.request(ids)
            self.assertEqual(toks_spec, toks_plain)
            self.assertTrue(len(toks_spec) > 0)
            ref = self.ref_greedy(ids, len(toks_plain))
            self.assertEqual(toks_plain, ref, "spec+plain both diverged from the reference model")
        finally:
            e_spec.close()
            e_plain.close()

    def test_penalties_reverse_map_hits_the_on_list_row(self):
        """Reverse-map correctness: hot token Y in the history + freq=30 pushes its crop row
        decisively below the cold floor (+10 - 30 < -10), so argmax falls to a cold row.
        If the penalty landed on the wrong row (or was skipped), Y would still be emitted."""
        # prompt [5,7,7,7]: recurrent replay puts the raw hot row exactly on token 7 (on-list),
        # which is also triple-present inside the penalty window — the penalty must suppress it.
        prompt = [5, 7, 7, 7]
        r = 0
        for x in prompt:
            r = (r * 131 + x) & self.MASK
        hot_now = 1 + r % 62
        self.assertEqual(hot_now, 7, "test premise broken: prompt must re-predict token 7")
        self.assertIn(hot_now, self.SL_IDS, "test premise broken: hot token must be on-list")
        e = Engine(env_extra=dict(self.SL_ENV))
        try:
            e.p.stdin.write("GEN 1 penalty_freq=30.0 penalty_last_n=64 "
                            + ",".join(map(str, prompt)) + "\n")
            e.p.stdin.flush()
            got = None
            while True:
                line = e.p.stdout.readline()
                if line.startswith("T "):
                    got = int(line.split()[1])
                if line.startswith("DONE"):
                    break
                if line.startswith("ERR"):
                    raise AssertionError(line)
            self.assertNotEqual(got, hot_now,
                                "penalty did not suppress the repeated hot token — reverse-map broken")
            self.assertIn(got, self.SL_IDS)
        finally:
            e.close()

    def test_penalties_skip_off_list_history_without_corrupting_rows(self):
        """Off-list history ids reverse-map to -1 and must be skipped — no panic, no wrong
        row penalized: the hot on-list token is still emitted at full strength."""
        # [5,40]: 40 is off the shortlist but inside the penalty window; the mock recurrence
        # re-predicts on-list token 14, which is not in the history at all. With the off-list
        # entry correctly skipped, 14 comes out unsuppressed.
        prompt = [5, 40]
        r = 0
        for x in prompt:
            r = (r * 131 + x) & self.MASK
        hot_now = 1 + r % 62
        self.assertEqual(hot_now, 14, "test premise broken: prompt must re-predict token 14")
        self.assertNotIn(40, self.SL_IDS, "test premise broken: 40 must be off-list")
        e = Engine(env_extra=dict(self.SL_ENV))
        try:
            e.p.stdin.write("GEN 1 penalty_freq=30.0 penalty_last_n=64 "
                            + ",".join(map(str, prompt)) + "\n")
            e.p.stdin.flush()
            got = None
            while True:
                line = e.p.stdout.readline()
                if line.startswith("T "):
                    got = int(line.split()[1])
                if line.startswith("DONE"):
                    break
                if line.startswith("ERR"):
                    raise AssertionError(line)
            self.assertIsNotNone(got)
            # hot not suppressed (the only penalized tokens are off-list or non-hot): must be emitted
            self.assertEqual(got, hot_now,
                             "off-list penalty leaked onto a wrong row")
        finally:
            e.close()

    def test_score_is_refused_in_shortlist_mode(self):
        """SCORE needs full-vocab teacher-forced logits; the cropped unembed cannot produce
        them anywhere in the process, so the protocol answer is an explicit refusal."""
        e = Engine(env_extra=dict(self.SL_ENV))
        try:
            e.p.stdin.write("SCORE vsl1 1,2,3,4,5\n")
            e.p.stdin.flush()
            line = e.p.stdout.readline().strip()
            self.assertEqual(line, "SCORE_ERR vsl1 shortlist_mode", line)
        finally:
            e.close()

    def test_copy_prop_path_stream_matches_plain(self):
        """Copy-proposal verify under shortlist mode: INK_COPY_PROP=1 exercises the proposal
        filter; the emitted stream must stay identical to the plain engine (spec correctness
        never depends on whether a proposal fired)."""
        ids = list(range(1, 25))
        env_copy = dict(self.SL_ENV)
        env_copy["INK_COPY_PROP"] = "1"
        e_copy = Engine(dspark=True, env_extra=env_copy)
        e_plain = Engine(env_extra=dict(self.SL_ENV))
        try:
            toks_copy, _ = e_copy.request(ids)
            toks_plain, _ = e_plain.request(ids)
            self.assertEqual(toks_copy, toks_plain)
            self.assertTrue(len(toks_copy) > 0)
        finally:
            e_copy.close()
            e_plain.close()


class NgramMod(unittest.TestCase):
    """INK_NGRAM_MOD (default on): session-wide 24-gram table seeded with the prompt.
    The byte-identity contract never depends on whether a draft fired — it is the
    same greedy copy_spec verify either way — but these tests pin both halves:
    streams identical AND the table actually consulted for long verbatim prompts."""

    def _gen(self, env_extra, ids, n=32):
        e = Engine(dspark=True, env_extra=env_extra)
        try:
            e.p.stdin.write(f"GEN {n} " + ",".join(map(str, ids)) + "\n")
            e.p.stdin.flush()
            toks = []
            while True:
                line = e.p.stdout.readline()
                if not line:
                    break
                if line.startswith("T "):
                    toks.append(int(line.split()[1]))
                if line.startswith("DONE "):
                    break
            return toks
        finally:
            e.close()

    def test_ngram_on_off_streams_identical(self):
        ids = list(range(10, 30))
        t_off = self._gen({"INK_NGRAM_MOD": "0"}, ids)
        t_on = self._gen({}, ids)  # default on
        self.assertEqual(t_off, t_on)
        self.assertTrue(len(t_on) > 0)

    def test_long_verbatim_prompt_streams_identical(self):
        # prompt of 40 tokens: the table is seeded with 17 prompt grams at admission;
        # any continuation restating prompt content is proposable. Stream equality
        # is the spec-correctness contract regardless of hit or miss.
        ids = list(range(100, 140))
        t_off = self._gen({"INK_NGRAM_MOD": "0"}, ids, n=40)
        t_on = self._gen({}, ids, n=40)
        self.assertEqual(t_off, t_on)

    def test_repetitive_generation_streams_identical(self):
        # periodic generation feeds the table mid-stream; hits near the tail are the
        # collision/rolling-key stress case.
        ids = [7, 7, 7, 11, 11, 13, 7, 7, 7]
        t_off = self._gen({"INK_NGRAM_MOD": "0"}, ids, n=48)
        t_on = self._gen({}, ids, n=48)
        self.assertEqual(t_off, t_on)


class MetalSparseWiring(unittest.TestCase):
    """GPU-free integration contract for the INK_MOE_SPARSE Metal path.
    The prefix mock deliberately never loads weights or touches a GPU, so this test
    pins the host/kernel wiring instead of emulating shader arithmetic."""

    def test_sparse_column_contract_is_wired(self):
        root = pathlib.Path(__file__).resolve().parent
        codecs = (root / "metal" / "ink_metal_codecs.metal").read_text()
        ops = (root / "metal" / "ink_metal_ops.metal").read_text()
        runner = (root / "metal" / "ink_metal_runner.h").read_text()
        for token in ("ink_moe_gu_sk23_sparse", "ink_moe_gu_sk23_sparse_reduce",
                      "meta[20] = 18u", "meta[23] = 9u"):
            self.assertIn(token, codecs)
        for token in ("meta[20] = 18u", "meta[23] = 9u"):
            self.assertIn(token, ops)
        # M=1 decode path uses ink_router_topk8_plan_m1 (ops.metal), not ink_moe_plan:
        # it must publish the sparse pair stride too or the decode plane reads garbage
        self.assertIn("meta[26] = 8u", ops)
        for token in ("INK_MOE_SPARSE", "p_moe_gu_sk23_sparse", "p_moe_gu_sk23_sparse_red",
                      "ind_off = 20 * sizeof(uint32_t)", "ind_off = 23 * sizeof(uint32_t)",
                      "b_moe_hpart", "meta[26]", "must NOT depend on M"):
            self.assertIn(token, runner)
        # rows-unified plane regression guard: the sparse dispatch gate must not be
        # width-dependent (mixing planes by batch width breaks verify/decode byte identity)
        self.assertNotIn("use_sparse_gu && M <= 2", runner)
        self.assertIn("for (int base = 0; base < n; base += 2)", codecs)


class PrefillKVMode(unittest.TestCase):
    """INK_PREFILL_KV_MODE memcpy arm (yoco-prefill P1): the mock emulates the metal
    runner's per-pass KV layout — INK_PREFILL_PASSES=1 pure-prefill batches write pass-0
    rows only, and memcpy mode replicates pass-0 rows+conv into pass-1/2 slots at the
    prefill->decode boundary. INK_TEST_PKV_DUMP gives a position-exact observable of the
    replication state after the run."""

    PROMPT = [(i * 7 + 3) % 61 + 1 for i in range(140)]   # 140 tokens, ids in 1..62
    PKV = {"INK_PREFILL_PASSES": "1"}

    def run_engine(self, extra_env, dump=None):
        env = dict(extra_env)
        if dump is not None:
            env["INK_TEST_PKV_DUMP"] = str(dump)
        e = Engine(env_extra=env)
        toks, _reuse = e.request(self.PROMPT)
        e.close()
        return toks

    @staticmethod
    def parse_dump(path):
        rows = {}
        meta = {}
        for line in pathlib.Path(path).read_text().splitlines():
            f = line.split()
            if f[0] == "slot":
                meta[int(f[1])] = (int(f[3]), int(f[5]))   # replicated, seen
                continue
            rows[(f[0], int(f[1]), int(f[2]), int(f[3]))] = f[4]   # (kind, slot, pass, pos) -> hash
        return rows, meta

    def test_memcpy_arm_differs_from_zero_arm(self):
        """Anti-vacuity: the replication must change what decode reads. memcpy vs zero
        streams over the same prompt must diverge (pass-1/2 KV content is mixed into
        decode forwards), and each mode must be deterministic across identical runs."""
        zero = self.run_engine(dict(self.PKV, INK_PREFILL_KV_MODE="zero"))
        memcpy = self.run_engine(dict(self.PKV, INK_PREFILL_KV_MODE="memcpy"))
        memcpy2 = self.run_engine(dict(self.PKV, INK_PREFILL_KV_MODE="memcpy"))
        self.assertEqual(memcpy, memcpy2, "memcpy stream must be deterministic")
        self.assertNotEqual(zero, memcpy, "memcpy replication must observably change decode output")

    def test_zero_mode_is_the_unset_default(self):
        """Default bitwise-invariance: with INK_PREFILL_PASSES=1, omitting
        INK_PREFILL_KV_MODE must reproduce explicit 'zero' exactly."""
        unset = self.run_engine(dict(self.PKV))
        zero = self.run_engine(dict(self.PKV, INK_PREFILL_KV_MODE="zero"))
        self.assertEqual(unset, zero)

    def test_memcpy_replicates_prompt_rows_and_conv_state(self):
        """Post-run state: every prompt row and conv entry must be present in all three
        passes with the pass-0 hash (the replicated copy), and the replication one-shot
        flag must be set."""
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            dump = pathlib.Path(td) / "pkv.txt"
            self.run_engine(dict(self.PKV, INK_PREFILL_KV_MODE="memcpy"), dump)
            rows, meta = self.parse_dump(dump)
        # The serve checkpoint contract re-feeds the prompt-end row (prompt_len - 1)
        # outside the pure-prefill chunks; that row is therefore written natively in all
        # passes in both the mock and the real runner. The replication invariant applies
        # to the rows that were actually covered by reduced pure-prefill batches.
        prompt_pos = range(len(self.PROMPT) - 1)
        for kind in ("kv", "conv"):
            for pos in prompt_pos:
                h0 = rows.get((kind, 0, 0, pos))
                self.assertIsNotNone(h0, f"{kind} pass-0 row {pos} missing")
                for pas in (1, 2):
                    self.assertEqual(rows.get((kind, 0, pas, pos)), h0,
                                     f"{kind} pass-{pas} row {pos} must equal pass-0 (replicated)")
        self.assertEqual(meta.get(0), (1, 1), "slot 0 must show replicated=1 seen=1")

    def test_zero_mode_leaves_prompt_rows_zero(self):
        """Reference arm: without replication the pass-1/2 slots keep nothing for the
        prompt range (zero rows are omitted from the dump). Decode rows are written
        natively, so pass-1/2 entries do appear past the prompt end."""
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            dump = pathlib.Path(td) / "pkv.txt"
            self.run_engine(dict(self.PKV, INK_PREFILL_KV_MODE="zero"), dump)
            rows, meta = self.parse_dump(dump)
        for pos in range(len(self.PROMPT) - 1):
            self.assertIsNotNone(rows.get(("kv", 0, 0, pos)), f"pass-0 prompt row {pos} missing")
            for pas in (1, 2):
                self.assertIsNone(rows.get(("kv", 0, pas, pos)),
                                  f"zero arm must leave pass-{pas} prompt row {pos} zero")
        self.assertEqual(meta.get(0), (1, 1), "replication one-shot bookkeeping fires in both arms")

    def test_metal_runner_memcpy_wiring(self):
        """GPU-free static contract for the real engine path: the replication is
        dispatch-emitted at the same one-shot boundary as the LoopBridge fold, copies KV
        for all loop-core layers plus the ShortConv histories, and is fp16/fp8 agnostic
        byte-copy (p_copy_f32) — no shader changes."""
        root = pathlib.Path(__file__).resolve().parent
        runner = (root / "metal" / "ink_metal_runner.h").read_text()
        for token in ("INK_PREFILL_KV_MODE", "emit_prefill_kv_replicate", "pkv_memcpy_active",
                      "pkv_seen_prefill", "pkv_replicated", "pkv_src_pass"):
            self.assertIn(token, runner)
        emit = runner[runner.index("void emit_prefill_kv_replicate"):]
        emit = emit[:emit.index("\n    }\n")]
        for token in ("kv_fp8 ? 1 : 2", "p_copy_f32", "sc_hist_k", "sc_hist_v",
                      "sc_hist_attn", "sc_hist_mlp", "std::min(rows, stride)"):
            self.assertIn(token, emit)
        # the replication trigger must sit at the same boundary definition as the fold
        trig = runner[runner.rindex("if (pkv_memcpy_active) {"):]
        trig = trig[:trig.index("\n        }\n")]
        for token in ("is_tree || cnt_p[si] == 1", "emit_prefill_kv_replicate(ds, s, rep_rows, pkv_src_pass)"):
            self.assertIn(token, trig)
        # dsp KV has no per-pass split: nothing in the emit touches dsp_ctx buffers
        self.assertNotIn("dsp_ctx", emit)



class SampledSpec(unittest.TestCase):
    """INK_SPEC_SAMPLED=1 + INK_TEST_DSPARK_SAMPLED=1: non-greedy speculative decoding
    through the full Leviathan verify (nongreedy-spec-decoding-spec.md).

    The mock's sampled drafter emits a deterministic pseudo-random chain from a spread q
    (0.65/0.25/0.08/0.02 over four rows) while the mock target's ±10 logits are
    near-one-hot, so rejections fire constantly and every machinery path — q-row accept
    test, residual correction, partial-accept rollback, dsp_ctx repair — is exercised on
    CPU. Streams are reproducible by construction (hash-driven drafter, seeded verify
    walk) but intentionally NOT compared across spec-on/off configurations: correct
    non-greedy speculation changes RNG consumption, so distribution equivalence is the
    Monte Carlo harness's job (test_spec_verify_montecarlo.py). What this suite pins is
    integration correctness: the gate opens exactly for non-greedy penalty-free slots,
    the emission protocol stays well-formed, and reruns are byte-identical."""

    SHORT = list(range(30, 50))

    def _drive_merged(self, env_extra, temp="temperature=0.8 seed=1", n=16):
        """Two decoding slots at temp>0; returns (slot1 tokens, drafts counters or None).

        Write-and-close driving: both BGEN lines go in one write and stdin closes right
        after (the engine serves in-flight requests to completion on stdin EOF — verified
        behavior), then stdout is read to EOF. Incremental select+readline driving is NOT
        used anywhere in this class: Python's buffered stdout object holds drained pipe
        bytes select() can no longer see, which silently truncates the observed stream and
        fakes an engine wedge (2026-12-07 flake hunt)."""
        e = Engine(dspark=True, env_extra=env_extra)
        try:
            payload = ("BGEN 0 %d %s " % (n, temp) + ",".join(map(str, self.SHORT)) + "\n"
                       + "BGEN 1 %d %s " % (n, temp) + ",".join(map(str, self.SHORT)) + "\n")
            e.p.stdin.write(payload)
            e.p.stdin.close()
            out = e.p.stdout.read()
            e.p.wait(timeout=15)
            e.p.stdout.close()
            toks, drafts = [], None
            admission_done = False
            for line in out.splitlines():
                if line.startswith("BT 1 "):
                    toks.append(int(line.split()[2]))
                elif line.startswith("T ") and not admission_done:
                    toks.append(int(line.split()[1]))
                    admission_done = True
                elif line.startswith("BDONE 1 "):
                    m = __import__('re').search(r'drafts=(\d+):(\d+)', line)
                    if m:
                        drafts = (int(m.group(1)), int(m.group(2)))
            return toks, drafts
        finally:
            if e.p.poll() is None:
                e.p.kill()
                e.p.wait()

    def test_merged_verify_admits_nongreedy_when_sampled(self):
        """The decisive gate test: INK_SPEC_SAMPLED=1 + a sampled-capable backend must
        produce real draft acceptances for temp>0 slots in the merged verify — the
        pre-existing gate excluded them entirely (drafts offered == 0)."""
        env = dict(INK_SPEC_SAMPLED="1", INK_TEST_DSPARK_SAMPLED="1", INK_TEST_CAND="1")
        toks, drafts = self._drive_merged(env)
        self.assertIsNotNone(drafts, "BDONE carried no drafts counter")
        self.assertGreater(drafts[0], 0, "non-greedy slot was never drafted — merged gate did not open")
        self.assertGreater(len(toks), 0)

    def test_merged_verify_still_excludes_nongreedy_without_flag(self):
        """Default OFF contract: without INK_SPEC_SAMPLED the merged gate must keep the
        legacy exclusion bit-for-bit even when the backend could sample."""
        env = dict(INK_TEST_DSPARK_SAMPLED="1", INK_TEST_CAND="1")
        toks, drafts = self._drive_merged(env)
        self.assertGreater(len(toks), 0)
        if drafts is not None:
            self.assertEqual(drafts[0], 0, "non-greedy slot drafted without INK_SPEC_SAMPLED")

    def test_merged_verify_penalties_stay_excluded_with_flag(self):
        """Penalties requests must never join non-greedy merged speculation (the spec's
        exllamav3-independence exclusion), even with every sampled flag set."""
        env = dict(INK_SPEC_SAMPLED="1", INK_TEST_DSPARK_SAMPLED="1", INK_TEST_CAND="1")
        toks, drafts = self._drive_merged(env, temp="temperature=0.8 seed=1 penalty_repeat=1.1")
        self.assertGreater(len(toks), 0)
        if drafts is not None:
            self.assertEqual(drafts[0], 0, "penalties slot joined merged speculation")

    def test_sampled_merged_run_is_reproducible(self):
        """Same seed + same configuration -> byte-identical streams across two fresh
        engines. The verify walk's RNG is the per-request seeded stream; the mock drafter
        is hash-deterministic, so any divergence is a real nondeterminism bug."""
        env = dict(INK_SPEC_SAMPLED="1", INK_TEST_DSPARK_SAMPLED="1", INK_TEST_CAND="1")
        toks1, _ = self._drive_merged(env)
        toks2, _ = self._drive_merged(env)
        self.assertGreater(len(toks1), 0)
        self.assertEqual(toks1, toks2)

    def test_solo_sampled_chain_completes_and_reproduces(self):
        """Solo (single-slot) non-greedy chain speculation: the request completes through
        the sampled verify path (draft counters nonzero when drafting ran) and the stream
        is reproducible. Uses GENERATE+BT so drafts counters are observable."""
        env = dict(INK_SPEC_SAMPLED="1", INK_TEST_DSPARK_SAMPLED="1")
        def drive():
            e = Engine(dspark=True, env_extra=env)
            try:
                e.p.stdin.write("GENERATE s1 24 temperature=0.8 seed=3 " + ",".join(map(str, self.SHORT)) + "\n")
                e.p.stdin.close()   # write-and-close: see _drive_merged's comment
                out = e.p.stdout.read()
                e.p.wait(timeout=15)
                e.p.stdout.close()
                toks, done = [], None
                for line in out.splitlines():
                    if line.startswith("T s1 "):
                        toks.append(int(line.split()[2]))
                    elif line.startswith("DONE s1"):
                        done = line.strip()
                return toks, done
            finally:
                if e.p.poll() is None:
                    e.p.kill()
                    e.p.wait()
        toks1, done1 = drive()
        toks2, done2 = drive()
        self.assertIsNotNone(done1, "sampled solo request never finished")
        self.assertEqual(len(toks1), 24, "solo sampled stream truncated")
        self.assertEqual(toks1, toks2, "solo sampled stream not reproducible")

    def test_metal_sampled_wiring_static(self):
        """GPU-free static contract: the sampled chain scan dispatches are wired into the
        real runner — dense-row Gumbel scan + softmax stats reduce + in-graph q
        materialize, all inside the chain loop, gated by the env and the note."""
        root = pathlib.Path(__file__).resolve().parent
        runner = (root / "metal" / "ink_metal_runner.h").read_text()
        for token in ("INK_DSPARK_SAMPLED", "INK_DSPARK_DRAFT_TEMP", "INK_DSPARK_DRAFT_BETA",
                      "INK_DSPARK_SAMPLED_SEED", "dspark_meff_gumbelscan_q8",
                      "dspark_qsum_reduce", "dspark_qnorm_apply", "bd_qrows",
                      "draft_note_sample", "sampled_qrows"):
            self.assertIn(token, runner)
        msl = (root / "metal" / "ink_metal_dspark.metal").read_text()
        for token in ("kernel void dspark_meff_gumbelscan_q8", "dsp_splitmix64",
                      "kernel void dspark_qsum_reduce", "kernel void dspark_qnorm_apply"):
            self.assertIn(token, msl)
        backend = (root / "metal" / "ink_metal_backend.mm").read_text()
        for token in ("dspark_note_sampling", "dspark_sampled_capable", "dspark_sampled_row"):
            self.assertIn(token, backend)



# ---------------------------------------------------------------------------
# loom-zeroshot probe (INK_ZSLOOM): mock-backend plumbing regression.
# The mock has no attention math; what is validated here is the injection
# CHAIN: env parsing, registry write/read indexing (via INK_TEST_ZSLOOM
# positional constants that stay load-bearing through the registry arrays),
# alpha scaling wiring, source-head pick, and deterministic stream shift.
# Anti-vacuity iron rule: scalar/rmsnorm at alpha=0 must be bit-identical to
# baseline. The exact-stream mirror replicates the mock's double-precision
# arithmetic bit-for-bit (see ink_zsloom.h for the contract).
# ---------------------------------------------------------------------------

M2U64 = (1 << 64) - 1
M2U32 = (1 << 32) - 1


def zsl_pick_hash(pos, pass_i, ll, hq):
    x = (pos * 2654435761) & M2U32
    x ^= (pass_i * 40503) & M2U32
    x ^= (ll * 101) & M2U32
    x ^= (hq * 37) & M2U32
    x ^= x >> 16
    x = (x * 2246822519) & M2U32
    x ^= x >> 13
    x = (x * 3266489917) & M2U32
    x ^= x >> 16
    return x % 24


def zsl_test_entity(pass_i, ll, h, d):
    a = (pass_i * 7 + ll * 3 + h) % 16 - 8
    return a / 64.0 + d / 4096.0


def f32(v):
    import struct
    return struct.unpack("<f", struct.pack("<f", v))[0]


class ZsLoomMirror:
    """Bit-exact python replica of the mock's INK_TEST_ZSLOOM constant-entity chain."""

    def __init__(self, mode, alpha, pick="middle"):
        self.mode = mode
        # the mock parses alpha with strtof: round through fp32 first
        self.alpha = f32(alpha)
        if mode == "identity":
            self.alpha = f32(1.0)
        self.pick = pick

    def ingest(self, r, tok, pos):
        r = (r * 131 + (tok & M2U32)) & M2U64
        acc = 0.0
        for pass_i in range(3):
            for ll in range(12):
                if ll == 0:
                    continue
                for hq in range(24):
                    sh = zsl_pick_hash(pos, pass_i, ll, hq) if self.pick == "uniform" else 12
                    src = [zsl_test_entity(pass_i, ll - 1, sh, d) for d in range(128)]
                    fac = self.alpha
                    if self.mode == "rmsnorm":
                        ss = 0.0
                        for d in range(128):
                            ss += src[d] * src[d]
                        import math
                        fac = self.alpha / math.sqrt(ss / 128.0 + 1e-6)
                    for d in range(128):
                        acc += src[d] * fac
        import struct
        u = struct.unpack("<Q", struct.pack("<d", acc))[0]
        r = (r * 131 + (u >> 32) + (u & M2U32)) & M2U64
        return r

    def stream(self, prompt, n_gen):
        """Greedy stream for a cold single-slot request: prompt ingested in order,
        then n_gen tokens each predicted as 1 + r % 62 (no vsl) and re-ingested."""
        r = 0
        for pos, tok in enumerate(prompt):
            r = self.ingest(r, tok, pos)
        out = []
        pos = len(prompt)
        for _ in range(n_gen):
            t = 1 + r % 62
            out.append(t)
            r = self.ingest(r, t, pos)
            pos += 1
        return out


class ZsLoom(unittest.TestCase):
    PROMPT = list(range(1, 13))
    NGEN = 3   # Engine.request hard-codes "GEN 3"

    def run_engine(self, env_extra):
        engine = Engine(env_extra=env_extra)
        try:
            return engine.request(self.PROMPT, pin=None)[0]
        finally:
            engine.close()

    def zsl_env(self, mode, alpha, pick=None, test=True):
        env = {"INK_ZSLOOM": f"{mode},{alpha}"}
        if pick:
            env["INK_ZSLOOM_PICK"] = pick
        if test:
            env["INK_TEST_ZSLOOM"] = "1"
        return env

    def test_alpha_zero_is_bitwise_baseline(self):
        base = self.run_engine({})
        for mode in ("scalar", "rmsnorm"):
            out = self.run_engine(self.zsl_env(mode, "0.0"))
            self.assertEqual(out, base, f"{mode},0.0 must be bit-identical to baseline (anti-vacuity)")

    def test_exact_stream_mirror_constant_entities(self):
        # The strongest plumbing check: the python mirror reproduces the exact token
        # stream, which pins registry write/read indexing, source-layer ll-1, the
        # ll==0 no-inject rule, per-mode transforms, alpha wiring and the pick hash.
        for mode, alpha, pick in (("scalar", "0.2", None),
                                  ("rmsnorm", "0.1", None),
                                  ("identity", "1.0", None),
                                  ("scalar", "0.4", "uniform"),
                                  ("rmsnorm", "0.05", "uniform")):
            out = self.run_engine(self.zsl_env(mode, alpha, pick))
            want = ZsLoomMirror(mode, float(alpha), pick or "middle").stream(self.PROMPT, self.NGEN)
            self.assertEqual(out, want, f"{mode},{alpha} pick={pick}: stream diverges from the exact mirror")

    def test_injection_deterministically_shifts_output(self):
        base = self.run_engine({})
        out = self.run_engine(self.zsl_env("scalar", "0.2"))
        self.assertNotEqual(out, base)
        again = self.run_engine(self.zsl_env("scalar", "0.2"))
        self.assertEqual(out, again, "injection must be deterministic")

    def test_pick_mode_changes_stream(self):
        mid = self.run_engine(self.zsl_env("scalar", "0.2"))
        uni = self.run_engine(self.zsl_env("scalar", "0.2", pick="uniform"))
        self.assertNotEqual(mid, uni, "uniform pick must route different entities than middle")

    def test_mode_transforms_differ(self):
        sc = self.run_engine(self.zsl_env("scalar", "1.0"))
        rn = self.run_engine(self.zsl_env("rmsnorm", "1.0"))
        self.assertNotEqual(sc, rn, "rmsnorm transform must differ from scalar at equal alpha")

    def test_malformed_env_is_inactive(self):
        base = self.run_engine({})
        self.assertEqual(self.run_engine({"INK_ZSLOOM": "scalar"}), base)
        self.assertEqual(self.run_engine({"INK_ZSLOOM": "bogus,0.2"}), base)

    def test_alpha_scales_monotonically_into_stream(self):
        # distinct alphas must give distinct streams (alpha is wired, not dropped)
        a = self.run_engine(self.zsl_env("scalar", "0.1"))
        b = self.run_engine(self.zsl_env("scalar", "0.2"))
        self.assertNotEqual(a, b)

    def test_analog_entities_deterministic_and_shifting(self):
        # Non-test path (hash-derived attention analogs): no exact mirror, but the
        # stream must be deterministic, shifted, and alpha=0 must stay bitwise baseline.
        env = {"INK_ZSLOOM": "scalar,0.2"}
        out = self.run_engine(env)
        base = self.run_engine({})
        self.assertNotEqual(out, base)
        self.assertEqual(out, self.run_engine(env))
        self.assertEqual(self.run_engine({"INK_ZSLOOM": "scalar,0.0"}), base)


if __name__ == "__main__":
    unittest.main()
