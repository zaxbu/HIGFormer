# Calcuate the accuracy according to the prediction and the true label.
def cal_acc(output, target, topk=(1,), loss_type='ce'):
    r"""Computes the precision@k for the specified values of k."""

    batch_size = target.size(0)
    if loss_type == 'ce':

        maxk = max(topk)

        _, pred = output.topk(maxk, 1, True, True)  # output: [b, class_num]
        pred = pred.t()  # [1, b]
        correct = pred.eq(target.view(1, -1).expand_as(pred))  # target: [b]

    elif loss_type == 'mse':
        output = output.t()  # output: [b, 1]
        correct = output.eq(target.view(1, -1).expand_as(output))

    res = []
    for k in topk:
        correct_k = correct[:k].view(-1).float().sum(0)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res


def cal_acc_nation(output, target, topk=(1,), loss_type='ce'):
    r"""Computes the precision@k for the specified values of k."""

    batch_size = target.size(0)
    if loss_type == 'ce':

        maxk = max(topk)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

    elif loss_type == 'mse':
        output = output.t()
        correct = output.eq(target.view(1, -1).expand_as(output))

    res = []
    for k in topk:
        correct_k = correct[:k].view(-1).float().sum(0)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res