import torch


class Metrics:
    _metrics_keys = []
    _decrease = []

    def __init__(self, name, samples):
        self.dataset_name = name
        self.samples = samples
        self.metrics_best = {}
        self.metrics_best_epoch = {}
        self.metrics_average = {}
        self.metrics_dict = {}

    def register(self, metrics: str):
        Metrics._metrics_keys.append(metrics)
        sn = float("inf") if metrics in Metrics._decrease else float("-inf")
        self.metrics_best[metrics] = sn
        self.metrics_best_epoch[metrics] = sn
        self.metrics_dict[metrics] = []
    
    @classmethod
    def set_decrease(cls, metrics):
        cls._decrease = metrics
    
    def write(self, metrics, value, epoch):
        dec = True if metrics in Metrics._decrease else False
        if isinstance(value, torch.Tensor):
            value = float(value.detach().cpu())
        self.metrics_dict[metrics].append(value)
        if dec:
            if value < self.metrics_best[metrics]:
                self.metrics_best[metrics] = value
                self.metrics_best_epoch[metrics] = epoch
                return True
            return False

        if value > self.metrics_best[metrics]:
            self.metrics_best[metrics] = value
            self.metrics_best_epoch[metrics] = epoch
            return True
        return False

    def get_best(self, metrics):
        return self.metrics_best[metrics]

    def current(self, metrics):
        return self.metrics_dict[metrics][-1]

    def average(self):
        for key in Metrics._metrics_keys:
            l = len(self.metrics_dict[key])
            assert l > 0
            self.metrics_average[key] = sum(self.metrics_dict[key]) / l
        


class MMetrics:
    def __init__(self, names: list[str], samples: list[int]=None):
        if samples == None:
            samples = [float("inf") for _ in range(len(names))]
        self.metrics_loggers = {name: Metrics(name, sample) for name, sample in zip(names, samples)}
        self.total_samples = sum(samples)
        self.nums_logger = len(names)
        self.metrics_average_best = {}
        self.average_best_epoch = {}
        self.metrics_current_best = {}

    def register(self, metrics_name):
        sn = float("inf") if metrics_name in Metrics._decrease else float("-inf")
        self.metrics_average_best[metrics_name] = sn
        self.average_best_epoch[metrics_name] = sn
        self.metrics_current_best[metrics_name] = [sn]
        for k, v in self.metrics_loggers.items():
            v.register(metrics_name)

    def registers(self, metrics_names, dec_metrics=[]):
        assert isinstance(metrics_names, list)
        assert isinstance(dec_metrics, list)
        for name in metrics_names:
            self.register(name)

        for name in dec_metrics:
            Metrics.set_decrease(name)

    def write(self, metrics, value, name, epoch):
        return self.metrics_loggers[name].write(metrics, value, epoch)
    
    def wirte(self, metrics, value):
        if not isinstance(value, list):
            value = [value] * 3
        assert len(value) == 1 or len(value) == 3
        if len(value) == 1:
            value = value * 3
        
        res = []
        for k, v in self.metrics_loggers.items():
            r = v.write(metrics, value)
            res.append(r)
        
        return res
    
    def get_best(self, metrics=None, name=None):
        if name:
            return self.metrics_loggers[name].get_best(metrics)
        if not metrics:
            return self.metrics_average_best
        return self.metrics_average_best[metrics]

    def average(self, metrics, epoch):
        if self.total_samples == float("inf"):
            return False
        s = 0.
        cur = []
        for k, v in self.metrics_loggers.items():
            cur.append(v.current(metrics))
            s += cur[-1] * v.samples
        
        avg = s / self.total_samples
        dec = True if metrics in Metrics._decrease else False
        if dec:
            if avg < self.metrics_average_best[metrics]:
                self.metrics_average_best[metrics] = avg
                self.average_best_epoch[metrics] = epoch
                self.metrics_current_best[metrics] = cur
                return True
            return False

        if avg > self.metrics_average_best[metrics]:
            self.metrics_average_best[metrics] = avg
            self.average_best_epoch[metrics] = epoch
            self.metrics_current_best[metrics] = cur
            return True
        return False

        
def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].contiguous().view(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res

