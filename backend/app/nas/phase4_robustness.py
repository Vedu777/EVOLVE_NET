"""Deterministic validation-only image corruption suite for Phase 4 robustness."""
from __future__ import annotations

import math
import torch
from torch.nn import functional as F

from .training import resolve_device


DEFAULT_CORRUPTIONS=("blur","gaussian_noise","low_light","brightness","haze",
                     "smoke","contrast_reduction","contrast_enhancement","reduced_resolution")


def perturb_images(images,corruption,*,severity=.25,seed=0):
    if not 0<=severity<=1:raise ValueError("severity must be between 0 and 1")
    if images.ndim!=4:raise ValueError("images must have shape [batch,channels,height,width]")
    x=images.clamp(0,1); kind=corruption.lower().replace("-","_")
    if kind=="gaussian_noise":
        generator=torch.Generator(device=x.device).manual_seed(int(seed))
        return (x+torch.randn(x.shape,device=x.device,dtype=x.dtype,generator=generator)*(.25*severity)).clamp(0,1)
    if kind=="blur":
        radius=max(1,int(round(severity*3)))
        kernel_size=2*radius+1
        coord=torch.arange(kernel_size,device=x.device,dtype=x.dtype)-radius
        sigma=max(.25,severity*2.0)
        kernel=torch.exp(-(coord**2)/(2*sigma*sigma));kernel=kernel/kernel.sum()
        channels=x.shape[1]
        horizontal=kernel.view(1,1,1,-1).expand(channels,1,1,-1)
        vertical=kernel.view(1,1,-1,1).expand(channels,1,-1,1)
        blurred=F.conv2d(x,horizontal,padding=(0,radius),groups=channels)
        return F.conv2d(blurred,vertical,padding=(radius,0),groups=channels).clamp(0,1)
    if kind=="low_light":return (x*(1-.85*severity)).clamp(0,1)
    if kind=="brightness":return (x+(severity*.35)).clamp(0,1)
    if kind=="haze":return ((1-.75*severity)*x+(.75*severity)).clamp(0,1)
    if kind=="smoke":
        generator=torch.Generator(device=x.device).manual_seed(int(seed))
        field=torch.rand((x.shape[0],1,max(2,x.shape[2]//16),max(2,x.shape[3]//16)),
                         device=x.device,dtype=x.dtype,generator=generator)
        field=F.interpolate(field,size=x.shape[-2:],mode="bilinear",align_corners=False)
        veil=(.5+field)*severity*.65
        return (x*(1-veil)+veil).clamp(0,1)
    if kind in ("contrast_reduction","contrast_enhancement"):
        factor=(1-.9*severity) if kind=="contrast_reduction" else (1+2*severity)
        return ((x-.5)*factor+.5).clamp(0,1)
    if kind=="reduced_resolution":
        scale=max(.12,1-.85*severity)
        size=(max(1,int(round(x.shape[-2]*scale))),max(1,int(round(x.shape[-1]*scale))))
        return F.interpolate(F.interpolate(x,size=size,mode="bilinear",align_corners=False),
                             size=x.shape[-2:],mode="bilinear",align_corners=False).clamp(0,1)
    raise ValueError(f"Unsupported image corruption: {corruption}")


def evaluate_robustness_suite(model,loader,device="auto",*,corruptions=None,severities=(.2,.5),seed=0,
                              max_batches=None,include_clean=True):
    """Return clean and per-condition accuracy; callers choose validation or final test loader."""
    device=resolve_device(device);model=model.to(device);model.eval()
    kinds=tuple(corruptions or DEFAULT_CORRUPTIONS)
    severities=tuple(float(value) for value in severities)
    if not kinds or any(value<=0 or value>1 for value in severities):
        raise ValueError("At least one corruption and severities in (0,1] are required")
    totals={};correct={};count=0
    with torch.inference_mode():
        for batch_index,(images,labels) in enumerate(loader):
            if max_batches is not None and batch_index>=max_batches:break
            images=images.to(device);labels=labels.to(device,dtype=torch.long)
            if include_clean:
                pred=model(images).argmax(dim=1)
                correct["clean"] = correct.get("clean",0)+int((pred==labels).sum().item())
                totals["clean"] = totals.get("clean",0)+labels.numel()
            count+=labels.numel()
            for kind in kinds:
                for severity in severities:
                    key=f"{kind}@{severity:g}"
                    transformed=perturb_images(images,kind,severity=severity,
                        seed=int(seed)+batch_index*1009+round(severity*10000))
                    predictions=model(transformed).argmax(dim=1)
                    correct[key]=correct.get(key,0)+int((predictions==labels).sum().item())
                    totals[key]=totals.get(key,0)+labels.numel()
    if not count:raise ValueError("Robustness evaluation loader is empty")
    scores={key:correct[key]/totals[key] for key in totals}
    perturbed=[value for key,value in scores.items() if key!="clean"]
    clean=scores.get("clean")
    return {"robustness_schema_version":"phase4-robustness-1.0",
        "robustness_accuracy":sum(perturbed)/len(perturbed),
        "robustness_average_perturbed_accuracy":sum(perturbed)/len(perturbed),
        "robustness_worst_case_accuracy":min(perturbed),
        "robustness_clean_accuracy":clean,
        "robustness_mean_degradation":(clean-sum(perturbed)/len(perturbed)) if clean is not None else None,
        "robustness_sample_count":count,"robustness_conditions":scores,
        "robustness_corruptions":list(kinds),"robustness_severities":list(severities),
        "robustness_seed":int(seed),"robustness_source":"validation_or_final_evaluation_loader",
        "robustness_score_definition":"mean accuracy over all configured perturbation/severity pairs; worst case is also reported",
        "robustness_metrics_are_measurements":True}
