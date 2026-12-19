'''
    Learning rate scheduler with warmup utility.
'''

class LRWarmup():
    '''
        Self-made learning rate scheduler with warmup.
    '''
    def __init__(self, epochs, max_lr, k):
        assert 0.05 < k < 0.95, 'k must be between 0.05 and 0.95'
        self.epochs = epochs
        self.max_lr = max_lr
        self.max_point = max(1, int(k * self.epochs))

    def __call__(self, epoch):
        return self.lr_warmup(epoch)

    def lr_warmup(self, epoch):
        # Returns a normalized multiplier in (0, 1] for torch.optim.lr_scheduler.LambdaLR.
        if epoch < self.max_point:
            return (epoch + 1) / self.max_point
        remaining = max(1, self.epochs - self.max_point)
        return max(0.0, (self.epochs - epoch) / remaining)