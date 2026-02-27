import torch
from collections import defaultdict


class Evaluator:
    """Evaluator for classification."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._y_true = []
        self._y_pred = []

    def process(self, logit, label):
        # logit (torch.Tensor): model output [batch, num_classes]
        # label (torch.LongTensor): ground truth [batch]
        pred = logit.argmax(dim=1)

        self._y_pred.extend(pred.tolist())
        self._y_true.extend(label.tolist())

    def evaluate(self, many_classes=None, med_classes=None, few_classes=None, classnames=None, print_per_class=False):
        correct = torch.tensor(self._y_pred).eq(torch.tensor(self._y_true))
        acc = correct.float().mean().mul_(100.0)
        print(f"* Overall accuracy: {acc:.2f}%")

        _per_class_correct = defaultdict(int)
        _per_class_total = defaultdict(int)
        _per_class_acc = defaultdict(float)

        for gt, pred in zip(self._y_true, self._y_pred):
            _per_class_correct[gt] += int(gt == pred)
            _per_class_total[gt] += 1

        for gt in _per_class_correct.keys():
            _per_class_acc[gt] = _per_class_correct[gt] / _per_class_total[gt]

        sorted_cls = sorted(_per_class_correct.keys())
        cls_accs = torch.Tensor([100.0 * _per_class_acc[gt] for gt in sorted_cls])
        mean_acc = torch.mean(cls_accs)
        print(f"* Mean class accuracy: {mean_acc:.2f}%")

        if (many_classes is not None) and (med_classes is not None) and (few_classes is not None):
            many_acc = torch.mean(cls_accs[many_classes])
            med_acc = torch.mean(cls_accs[med_classes])
            few_acc = torch.mean(cls_accs[few_classes])
            print(f"* Many: {many_acc:.2f}%  Med: {med_acc:.2f}%  Few: {few_acc:.2f}%")

        if print_per_class and classnames is not None:
            print("\n* Per-class accuracy (test set):")
            for i, cls_idx in enumerate(sorted_cls):
                name = classnames[cls_idx] if cls_idx < len(classnames) else str(cls_idx)
                acc_i = cls_accs[i].item()
                total = _per_class_total[cls_idx]
                correct_i = _per_class_correct[cls_idx]
                print(f"  [{cls_idx:3d}] {name}: {acc_i:6.2f}%  ({correct_i}/{total})")
