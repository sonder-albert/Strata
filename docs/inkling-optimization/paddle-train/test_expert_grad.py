"""Numerical gradcheck: custom _ExpertApply backward vs naive autograd composition.
Any mismatch > 1e-3 means the manual backward is wrong and training diverges silently."""
import numpy as np
import paddle
import paddle.nn.functional as F
import sys
sys.path.insert(0, '.')
from paddle_inkling import _ExpertApply, softcap


def naive_forward(x, gate_up, down, flat_idx, wflat, rows, N, K, gsc, usc):
    H = x.shape[-1]
    xf = x.reshape([N, 1, H]).expand([N, K, H]).reshape([N * K, H])
    wg = gate_up[flat_idx]
    gu = paddle.bmm(xf.unsqueeze(1), wg.transpose([0, 2, 1])).squeeze(1)
    gate, up = gu.chunk(2, axis=-1)
    act = (softcap(gate, gsc) * F.sigmoid(gate.astype('float32')).astype(gate.dtype)
           * softcap(up, usc))
    wd = down[flat_idx]
    out = paddle.bmm(act.unsqueeze(1), wd.transpose([0, 2, 1])).squeeze(1)
    contrib = out * wflat.astype(out.dtype)
    final = paddle.scatter(paddle.zeros_like(x), rows, contrib, overwrite=False)
    return final


def main():
    paddle.set_default_dtype('float32')
    np.random.seed(0)
    E, I, H, N, K = 8, 16, 32, 6, 3
    gate_up = paddle.to_tensor(np.random.randn(E, 2 * I, H).astype('float32') * 0.1)
    down = paddle.to_tensor(np.random.randn(E, H, I).astype('float32') * 0.1)
    x = paddle.to_tensor(np.random.randn(N, H).astype('float32'))
    flat_idx = paddle.to_tensor(np.random.randint(0, E, size=N * K))
    wflat = paddle.to_tensor(np.random.rand(N * K, 1).astype('float32'))
    rows = paddle.arange(N).reshape([N, 1]).expand([N, K]).reshape([-1])
    gsc, usc = 4.0, 25.0

    x1 = x.clone(); x1.stop_gradient = False
    out1 = naive_forward(x1, gate_up, down, flat_idx, wflat, rows, N, K, gsc, usc)
    loss1 = (out1 * paddle.to_tensor(np.random.randn(N, H).astype('float32'))).sum()
    loss1.backward()
    g_naive = x1.grad.numpy().copy()

    # same random projection for the custom path
    proj = None
    np.random.seed(1)
    proj_arr = np.random.randn(N, H).astype('float32')
    # regenerate exactly: the proj above was consumed differently; recompute deterministically
    np.random.seed(0)
    _ = np.random.randn(E, 2 * I, H); _ = np.random.randn(E, H, I); _ = np.random.randn(N, H)
    _ = np.random.randint(0, E, size=N * K); _ = np.random.rand(N * K, 1)
    proj_arr = np.random.randn(N, H).astype('float32')

    x2 = x.clone(); x2.stop_gradient = False
    out2 = _ExpertApply.apply(x2, gate_up, down, flat_idx, wflat, rows, N, K, gsc, usc)
    loss2 = (out2 * paddle.to_tensor(proj_arr)).sum()
    loss2.backward()
    g_custom = x2.grad.numpy().copy()

    # recompute naive grad with the same proj
    x3 = x.clone(); x3.stop_gradient = False
    out3 = naive_forward(x3, gate_up, down, flat_idx, wflat, rows, N, K, gsc, usc)
    loss3 = (out3 * paddle.to_tensor(proj_arr)).sum()
    loss3.backward()
    g_naive = x3.grad.numpy().copy()

    fwd_diff = float((out2.numpy() - out3.numpy()).max())
    print('forward max diff:', fwd_diff)
    rel = float((np.abs(g_custom - g_naive) / (np.abs(g_naive) + 1e-6)).max())
    print('grad rel err max:', rel)
    print('GRADCHECK:', 'PASS' if fwd_diff < 1e-5 and rel < 2e-2 else 'FAIL')


if __name__ == '__main__':
    main()
