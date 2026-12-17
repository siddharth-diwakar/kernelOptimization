import torch


def residual_rmsnorm(x, residual, weight, eps=1e-6):
    '''
    With layer output [2,3] and residual [1,1] and weights [1,1]
    11: summed = [3,4]
    12: mean_square = (9 + 16) /2
    13: rms = sqrt(mean_square) = 3.356
    returns summed values divided by rms
    '''
    
    summed = x + residual
    mean_square = summed.square().mean(dim=-1, keepdim=True)
    rms = (mean_square + eps).sqrt()
    return (summed / rms) * weight


if __name__ == "__main__":
    x = torch.tensor([[2.0, 3.0], [0.0, 2.0], [0.0, 0.0]])
    residual = torch.tensor([[1.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    weight = torch.tensor([2.0, 1.0])
    expected = torch.tensor([[1.6971, 1.1314], [0.0, 1.4142], [0.0, 0.0]])

    output = residual_rmsnorm(x, residual, weight)
    torch.testing.assert_close(output, expected, atol=1e-4, rtol=0)
    print(output)
    print("Reference check passed.")