def mse_loss(predictions, targets):
    return sum((p - t) ** 2 for p, t in zip(predictions, targets))


def train(model, xs, ys, steps, lr):
    losses = []
    for _ in range(steps):
        # 1. forward pass
        preds = [model(x) for x in xs]
        # 2. compute loss
        loss = mse_loss(preds, ys)
        # 3-4 zero grads, then backprop
        model.zero_grad()
        loss.backward()
        # 5. update weights
        for p in model.parameters():
            p.data -= lr * p.grad
        # 6. record loss
        losses.append(loss.data)
    return losses
