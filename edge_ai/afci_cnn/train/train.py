"""训练 -> 评估 -> int8 后量化 -> 导出 F28P55 固件头文件。

用法:
  python3 train.py --synthetic            # 用合成数据自检整条流水线
  python3 train.py --data /路径/Downloads  # 用你的真实数据（含钨球头/铜球头）
"""
import argparse
import numpy as np
import config as C
import data as D
from cnn_numpy import CNN, softmax_xent
import quantize as Q
import export_c as E


def split_by_group(g, val_frac=0.25, seed=0):
    rng = np.random.default_rng(seed)
    groups = np.unique(g)
    rng.shuffle(groups)
    n_val = max(1, int(len(groups) * val_frac))
    val_g = set(groups[:n_val].tolist())
    val_mask = np.array([gi in val_g for gi in g])
    return ~val_mask, val_mask


def accuracy(pred, y):
    return float((pred == y).mean())


def train_model(Xtr, ytr, Xva, yva, epochs=40, bs=64, lr=2e-3, seed=0):
    model = CNN(seed=seed)
    n = len(Xtr)
    rng = np.random.default_rng(seed)
    best = None
    best_acc = -1
    for ep in range(epochs):
        idx = rng.permutation(n)
        losses = []
        for s in range(0, n, bs):
            b = idx[s:s + bs]
            logits = model.forward(Xtr[b], train=True)
            loss, dlog = softmax_xent(logits, ytr[b])
            model.step(model.backward(dlog), lr=lr)
            losses.append(loss)
        va = accuracy(model.predict(Xva), yva) if len(Xva) else accuracy(model.predict(Xtr), ytr)
        if va >= best_acc:
            best_acc = va
            best = {k: v.copy() for k, v in model.P.items()}
        if ep % 5 == 0 or ep == epochs - 1:
            print("  epoch %2d  loss=%.4f  val_acc=%.3f" % (ep, np.mean(losses), va))
    model.P = best
    return model, best_acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default=None, help="包含钨球头/铜球头的根目录")
    ap.add_argument("--synthetic", action="store_true", help="用合成数据自检")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--export", action="store_true", default=True)
    args = ap.parse_args()

    if args.synthetic or args.data is None:
        print("== 使用合成数据（自检模式）==")
        X, y = D.make_synthetic(n_per_class=400)
        g = np.arange(len(X))                      # 每窗独立
    else:
        print("== 加载真实数据:", args.data, "==")
        X, y, g, mat = D.load_folder(args.data)
        print("   样本窗 %d (arc=%d normal=%d), 文件 %d 个" %
              (len(X), int((y == 1).sum()), int((y == 0).sum()), len(np.unique(g))))

    tr, va = split_by_group(g)
    Xtr, ytr, Xva, yva = X[tr], y[tr], X[va], y[va]
    print("训练窗 %d, 验证窗 %d" % (len(Xtr), len(Xva)))

    print("\n[1] 训练 float CNN ...")
    model, va_acc = train_model(Xtr, ytr, Xva, yva, epochs=args.epochs)
    print("float 验证准确率: %.3f" % va_acc)

    print("\n[2] int8 后量化 + 校准 ...")
    qp = Q.build_quant_params(model, Xtr[:min(len(Xtr), 256)])

    # 评估 int8（与设备端逐位一致的整数推理）
    xq_va = Q.quantize_input(qp, Xva if len(Xva) else Xtr)
    yref = yva if len(Xva) else ytr
    logits_q = Q.quant_infer(qp, xq_va)
    pred_q = logits_q.argmax(axis=1)
    print("int8  验证准确率: %.3f  (float=%.3f)" % (accuracy(pred_q, yref), va_acc))

    if args.export:
        print("\n[3] 导出 F28P55 头文件 ...")
        E.write_config_header()
        wpath = E.write_weights_header(qp)
        # 选若干验证样本（两类都有）做主机端逐位测试向量
        sel0 = np.where(yref == 0)[0][:4]
        sel1 = np.where(yref == 1)[0][:4]
        sel = np.concatenate([sel0, sel1]) if len(sel1) else np.arange(min(8, len(xq_va)))
        xqT = xq_va[sel]
        lgT = Q.quant_infer(qp, xqT)
        tpath = E.write_testvec_header(xqT, lgT)

        # 原始 int16 窗（对归一化窗施加任意增益/偏置，验证设备端预处理能复原）
        Xf_sel = (Xva if len(Xva) else Xtr)[sel].reshape(len(sel), -1)
        raw = np.clip(np.round(Xf_sel * 2000.0 + 8000.0), -32768, 32767).astype(np.int16)
        rpath = E.write_rawvec_header(raw, lgT.argmax(axis=1))
        print("   ->", wpath)
        print("   ->", tpath)
        print("   ->", rpath)
        print("   导出 %d 条测试向量（arc=%d, normal=%d）" %
              (len(sel), int((yref[sel] == 1).sum()), int((yref[sel] == 0).sum())))

    print("\n完成。")


if __name__ == "__main__":
    main()
