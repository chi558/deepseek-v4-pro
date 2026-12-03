"""Named stacks. All keep the model architecture and the HW format unchanged."""
def gptq(scale='mse',damp=.01,tokens=4096,**extra):
    return {'round':'gptq','scale':scale,'damp':damp,'cal_tokens':tokens,**extra}

CONFIGS={
    # Reproductions of the earlier single-method rows.
    'RTN':{'round':'rtn','scale':'absmax'},
    'RTN+MSE':{'round':'rtn','scale':'mse'},
    'GPTQ+MSE[256,d1]':gptq(tokens=256),
    # Scale chosen on the activation-weighted error instead of plain weight MSE.
    'RTN+Hess':{'round':'rtn','scale':'hess','cal_tokens':4096},
    # Calibration volume and damping.
    'GPTQ+MSE[all,d1]':gptq(),
    'GPTQ+MSE[all,d5]':gptq(damp=.05),
    'GPTQ+MSE[all,d20]':gptq(damp=.2),
    'GPTQ+MSE[all,d100]':gptq(damp=1.),
    'GPTQ+Hess[all,d5]':gptq(scale='hess',damp=.05),
    # Hessian from A8-quantized inputs, MoEQuant affinity weighting.
    'GPTQ+MSE+A8H[all,d5]':gptq(damp=.05,act_hess=True),
    'GPTQ+MSE+AGQ[all,d5]':gptq(damp=.05,affinity=True),
    # Asymmetric calibration: quantized path on quantized inputs vs original on original.
    'GPTQ+MSE+A8H+Asym1[all,d5]':gptq(damp=.05,act_hess=True,asym=1.),
    'GPTQ+MSE+A8H+Asym.1[all,d5]':gptq(damp=.05,act_hess=True,asym=.1),
    'RTN+MSE+A8H+Asym1':{'round':'rtn','scale':'mse','cal_tokens':4096,'act_hess':True,'asym':1.},
    # Joint learned rounding on top.
    'RTN+MSE+Refine64':{'round':'rtn','scale':'mse','cal_tokens':4096,'refine':64},
    'GPTQ+MSE[all,d5]+Refine64':gptq(damp=.05,refine=64),
    # Follow-up after the first pass: heavier damping kept improving both domains.
    'GPTQ+MSE[all,d50]':gptq(damp=.5),
    'GPTQ+MSE[all,d200]':gptq(damp=2.),
    'GPTQ+MSE[all,d400]':gptq(damp=4.),
    'GPTQ+MSE[all,d1000]':gptq(damp=10.),
    'GPTQ+absmax[all,d100]':gptq(scale='absmax',damp=1.),
    'GPTQ+MSE[256,d100]':gptq(damp=1.,tokens=256),
    'GPTQ+MSE+AGQ[all,d100]':gptq(damp=1.,affinity=True),
    'GPTQ+MSE+A8H+Asym1[all,d100]':gptq(damp=1.,act_hess=True,asym=1.),
    'GPTQ+MSE[all,d100]+Refine64':gptq(damp=1.,refine=64),
}
