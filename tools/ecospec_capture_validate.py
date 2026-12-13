"""EcoSpec Phase-1 capture validation + first-look analysis (2026-12-13).

Anti-vacuity gates for the three-stream aligned capture:
  G1  TKD2 steps >= 1500 per nd (ubar bar was 2000; chain windows yield fewer
      decode steps per token because speculation absorbs several per window)
  G2  M histogram contains M>1 rows (verify windows recorded — without these
      the EcoSpec label stream does not exist)
  G3  prefill contamination share reported (M rows whose window is actually a
      prefill chunk; chain capture at nd<=6 should show M<=7 verify rows —
      M>8 rows are prefill or merged-prefill artifacts and EXCLUDED from join)
  G4  latent records exist, nonzero dims >= 200/256, adjacent-step distance > 0
  G5  top8 rows joinable to latent records on (slot, apos, i) at coverage >= 90%

Output: /tmp/ecospec_validate_report.json + stdout summary. Read-only.
"""
import json, math, os, struct, sys

def load_tkd(path):
    """TKD2 + TKD3. v3 layout: hdr[8], then M int32 pos deltas (pos[m]-pos[0]),
    then per-visit M rows of top_k. Deltas make every verify row's true position
    exact even under chain partial rejects (pos linearity broken)."""
    meta = json.load(open(path + '.meta.json'))
    nv, tk = meta['n_visits'], meta['top_k']
    fmt = meta.get('format', 2)
    data = open(path, 'rb').read()
    recs = []
    off = 0
    while off + 32 <= len(data):
        hdr = struct.unpack('<8i', data[off:off + 32])
        magic = 0x544B4433 if fmt == 3 else 0x544B4432
        if hdr[0] != magic or hdr[7] < 1 or hdr[7] > 16:
            break
        M = hdr[7]
        body = off + 32
        deltas = []
        if fmt == 3:
            if body + M * 4 > len(data):
                break
            deltas = list(struct.unpack(f'<{M}i', data[body:body + M * 4]))
            body += M * 4
        need = nv * M * tk * 4
        if body + need > len(data):
            break
        rows = []
        for v in range(nv):
            for m in range(M):
                vb = body + (v * M + m) * tk * 4
                rows.append(struct.unpack(f'<{tk}i', data[vb:vb + tk * 4]))
        recs.append({'pos': hdr[2], 'tok': hdr[3], 'M': M, 'rows': rows, 'deltas': deltas})
        off = body + need
    return recs, (nv, tk)

def load_dld1(path):
    data = open(path, 'rb').read()
    recs = []
    off = 0
    while off + 1056 <= len(data):
        hdr = struct.unpack('<8i', data[off:off + 32])
        if hdr[0] != 0x444C4431:
            break
        lat = struct.unpack('<256f', data[off + 32:off + 1056])
        recs.append({'slot': hdr[2], 'apos': hdr[3], 'i': hdr[4], 'plen': hdr[5],
                     'tok': hdr[6], 'path': hdr[7], 'lat': lat})
        off += 1056
    return recs

def main():
    report = {}
    for nd in (1, 3, 6):
        ndr = {}
        tk_path = f'/tmp/ecospec_topk.bin.nd{nd}'
        lat_path = f'/tmp/ecospec_latent.bin.nd{nd}'
        t8_path = f'/tmp/ecospec_top8.jsonl.nd{nd}'
        if os.path.exists(tk_path) and os.path.exists(tk_path + '.meta.json'):
            recs, shape = load_tkd(tk_path)
            mhist = {}
            for r in recs:
                mhist[r['M']] = mhist.get(r['M'], 0) + 1
            # prefill chunks write pos deltas 0,1,2,...,M-1 strictly linear AND large M;
            # verify windows of a chain at nd also look linear for full accepts.
            # the robust separation: verify windows can never exceed nd+1 rows
            # (max nd=6 -> 7); M>8 rows are always prefill/merged artifacts.
            verifyish = sum(v for m, v in mhist.items() if 2 <= m <= 8)
            prefillish = sum(v for m, v in mhist.items() if m > 8)
            ndr['tkd2_steps'] = len(recs)
            ndr['m_histogram'] = mhist
            ndr['verify_rows_2to8'] = verifyish
            ndr['suspect_rows_gt8'] = prefillish
            ndr['g1_volume'] = len(recs) >= 1500
            ndr['g2_verify_rows'] = verifyish > 50
        else:
            ndr['tkd2_steps'] = 0
            ndr['error'] = 'topk missing'
        if os.path.exists(lat_path):
            lats = load_dld1(lat_path)
            if lats:
                nzmin = min(sum(1 for v in l['lat'] if v != 0.0) for l in lats[:200])
                dists = [math.dist(lats[j]['lat'], lats[j + 1]['lat']) for j in range(min(200, len(lats) - 1))]
                ndr['latent_records'] = len(lats)
                ndr['latent_nz_min'] = nzmin
                ndr['latent_stepdist_med'] = sorted(dists)[len(dists) // 2] if dists else 0
                ndr['g4_latent'] = nzmin >= 200 and (ndr['latent_stepdist_med'] > 1e-3)
                paths = {}
                for l in lats:
                    paths[l['path']] = paths.get(l['path'], 0) + 1
                ndr['latent_path_hist'] = paths
            else:
                ndr['latent_records'] = 0
        if os.path.exists(t8_path) and os.path.exists(lat_path):
            lat_keys = set((l['slot'], l['apos'], l['i']) for l in load_dld1(lat_path))
            n8 = 0
            hit = 0
            for line in open(t8_path):
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                n8 += 1
                if (row['slot'], row['apos'], row['i']) in lat_keys:
                    hit += 1
                if n8 >= 3000:
                    break
            cov = hit / n8 if n8 else 0.0
            ndr['top8_rows_sampled'] = n8
            ndr['top8_join_coverage'] = round(cov, 4)
            ndr['g5_join'] = cov >= 0.9
        gates = [ndr.get(k) for k in ('g1_volume', 'g2_verify_rows', 'g4_latent', 'g5_join')]
        ndr['verdict'] = 'PASS' if all(gates) and len(gates) == 4 else 'INCOMPLETE' if any(gates) else 'FAIL/EMPTY'
        report[f'nd{nd}'] = ndr
    json.dump(report, open('/tmp/ecospec_validate_report.json', 'w'), indent=1)
    print(json.dumps(report, indent=1))

if __name__ == '__main__':
    main()
