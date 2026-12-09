"""Validation-only calibration, confidence, entropy, and shift uncertainty tools."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .phase4_robustness import perturb_images
from .training import resolve_device


CALIBRATION_SCHEMA_VERSION="phase4-calibration-1.0"


def probabilities_from_logits(logits,temperature=1.0):
    if temperature<=0:raise ValueError("temperature must be positive")
    return torch.softmax(logits/float(temperature),dim=-1)


def predictive_entropy(probabilities):
    probs=torch.as_tensor(probabilities,dtype=torch.float64).clamp_min(1e-12)
    probs=probs/probs.sum(dim=-1,keepdim=True).clamp_min(1e-12)
    return -(probs*probs.log()).sum(dim=-1)


def calibration_metrics(probabilities,labels,*,num_bins=15):
    probs=torch.as_tensor(probabilities,dtype=torch.float64)
    labels=torch.as_tensor(labels,dtype=torch.long)
    if probs.ndim!=2 or labels.ndim!=1 or probs.shape[0]!=labels.shape[0] or probs.shape[0]==0:
        raise ValueError("Expected non-empty probabilities [N,C] and labels [N]")
    if num_bins<1:raise ValueError("num_bins must be positive")
    probs=probs.clamp(1e-12,1);probs=probs/probs.sum(dim=1,keepdim=True)
    confidence,predicted=probs.max(dim=1);correct=predicted.eq(labels)
    edges=torch.linspace(0,1,num_bins+1,dtype=probs.dtype)
    bins=[];ece=0.0;mce=0.0
    for index in range(num_bins):
        lower,upper=edges[index],edges[index+1]
        mask=(confidence>lower)&(confidence<=upper if index<num_bins-1 else confidence<=upper)
        if index==0:mask=(confidence>=lower)&(confidence<=upper)
        if not mask.any():
            bins.append({"lower":float(lower),"upper":float(upper),"count":0,
                         "mean_confidence":None,"accuracy":None,"gap":None})
            continue
        mean_conf=float(confidence[mask].mean());accuracy=float(correct[mask].double().mean())
        gap=abs(mean_conf-accuracy);ece+=float(mask.double().mean())*gap;mce=max(mce,gap)
        bins.append({"lower":float(lower),"upper":float(upper),"count":int(mask.sum()),
                     "mean_confidence":mean_conf,"accuracy":accuracy,"gap":gap})
    one_hot=F.one_hot(labels,num_classes=probs.shape[1]).to(probs.dtype)
    brier=float(((probs-one_hot)**2).sum(dim=1).mean())
    nll=float(-probs[torch.arange(len(labels)),labels].log().mean())
    return {"sample_count":int(len(labels)),"accuracy":float(correct.double().mean()),
        "mean_confidence":float(confidence.mean()),"ece":ece,"maximum_calibration_error":mce,
        "brier_score":brier,"negative_log_likelihood":nll,
        "mean_predictive_entropy":float(predictive_entropy(probs).mean()),
        "reliability_bins":bins}


def fit_temperature(logits,labels,*,max_iter=60):
    logits=torch.as_tensor(logits,dtype=torch.float64).detach().cpu()
    labels=torch.as_tensor(labels,dtype=torch.long).detach().cpu()
    if logits.ndim!=2 or logits.shape[0]!=labels.shape[0] or logits.shape[0]<2:
        return {"temperature":1.0,"status":"insufficient_calibration_samples"}
    log_temperature=torch.zeros((),dtype=torch.float64,requires_grad=True)
    optimizer=torch.optim.LBFGS([log_temperature],lr=.1,max_iter=max_iter,line_search_fn="strong_wolfe")
    def closure():
        optimizer.zero_grad()
        temperature=log_temperature.exp().clamp(.05,20)
        loss=F.cross_entropy(logits/temperature,labels)
        loss.backward()
        return loss
    try:
        optimizer.step(closure)
        temperature=float(log_temperature.detach().exp().clamp(.05,20))
        return {"temperature":temperature,"status":"fitted_on_validation_fit_partition",
                "sample_count":len(labels)}
    except (RuntimeError,ValueError) as exc:
        return {"temperature":1.0,"status":"fit_failed","error":f"{type(exc).__name__}: {exc}"}


def _collect_logits(model,loader,device,*,max_batches=None):
    chunks=[];label_chunks=[];model.to(device);model.eval()
    with torch.inference_mode():
        for batch_index,(images,labels) in enumerate(loader):
            if max_batches is not None and batch_index>=max_batches:break
            logits=model(images.to(device))
            if logits.ndim!=2 or not torch.isfinite(logits).all():
                raise ValueError("Model must return finite [batch, classes] logits")
            chunks.append(logits.detach().cpu().double());label_chunks.append(labels.detach().cpu().long())
    if not chunks:raise ValueError("Prediction loader is empty")
    return torch.cat(chunks),torch.cat(label_chunks)


def evaluate_calibration(model,loader,device="auto",*,num_bins=15,seed=0,
                         confidence_warning_threshold=.9,entropy_warning_threshold=None,
                         max_batches=None,store_probabilities=True):
    """Fit temperature on one validation partition; measure calibration on a disjoint part."""
    device=resolve_device(device)
    logits,labels=_collect_logits(model,loader,device,max_batches=max_batches)
    n=len(labels);generator=torch.Generator().manual_seed(seed);order=torch.randperm(n,generator=generator)
    fit_count=max(1,min(n-1,int(round(n*.7)))) if n>1 else n
    fit_idx=order[:fit_count];eval_idx=order[fit_count:] if fit_count<n else order
    fit=fit_temperature(logits[fit_idx],labels[fit_idx]) if fit_count>=2 else {
        "temperature":1.0,"status":"insufficient_calibration_samples","sample_count":fit_count}
    temperature=fit["temperature"]
    raw=probabilities_from_logits(logits[eval_idx],1.0)
    calibrated=probabilities_from_logits(logits[eval_idx],temperature)
    raw_metrics=calibration_metrics(raw,labels[eval_idx],num_bins=num_bins)
    calibrated_metrics=calibration_metrics(calibrated,labels[eval_idx],num_bins=num_bins)
    confidence,prediction=calibrated.max(dim=1);entropy=predictive_entropy(calibrated)
    warning_mask=confidence>=confidence_warning_threshold
    if entropy_warning_threshold is not None:warning_mask|=entropy>=entropy_warning_threshold
    per_sample=[]
    for local,index in enumerate(eval_idx.tolist()):
        item={"sample_index":int(index),"label":int(labels[index]),"predicted_class":int(prediction[local]),
            "confidence":float(confidence[local]),"entropy":float(entropy[local]),
            "correct":bool(prediction[local].item()==labels[index].item()),
            "high_uncertainty_warning":bool(warning_mask[local])}
        if store_probabilities:item["probabilities"]=[float(x) for x in calibrated[local]]
        per_sample.append(item)
    return {"schema_version":CALIBRATION_SCHEMA_VERSION,
        "data_protocol":"validation data only; deterministic 70/30 calibration-fit/evaluation split",
        "calibration_fit":fit,"evaluation_dataset":"validation",
        "evaluation_sample_count":len(eval_idx),"class_count":int(logits.shape[1]),
        "raw_metrics":raw_metrics,"temperature_scaled_metrics":calibrated_metrics,
        "confidence_warning_threshold":confidence_warning_threshold,
        "entropy_warning_threshold":entropy_warning_threshold,
        "high_uncertainty_fraction":float(warning_mask.double().mean()),
        "uncertainty_warning":"Thresholds are indicators, not guarantees of error or OOD detection.",
        "per_sample_predictions":per_sample}


def ensemble_disagreement(probability_tensors):
    """Return entropy and mutual-information disagreement for [models,samples,classes]."""
    probs=torch.as_tensor(probability_tensors,dtype=torch.float64)
    if probs.ndim!=3 or probs.shape[0]<2:raise ValueError("At least two models of [N,C] probabilities are required")
    probs=probs.clamp_min(1e-12);probs=probs/probs.sum(dim=2,keepdim=True)
    mean=probs.mean(dim=0)
    predictive=predictive_entropy(mean);expected=predictive_entropy(probs).mean(dim=0)
    vote=probs.argmax(dim=2)
    classes=probs.shape[2]
    counts=F.one_hot(vote,num_classes=classes).to(torch.float64).mean(dim=0)
    return {"predictive_entropy":predictive.tolist(),"expected_entropy":expected.tolist(),
        "mutual_information_disagreement":(predictive-expected).clamp_min(0).tolist(),
        "vote_entropy":predictive_entropy(counts).tolist(),
        "interpretation":"ensemble disagreement heuristic; not calibrated probability"}


def evaluate_uncertainty_under_shift(model,loader,device="auto",*,corruptions=("gaussian_noise","blur","low_light","reduced_resolution"),
                                     severity=.5,seed=0,max_batches=None):
    device=resolve_device(device);model=model.to(device);model.eval();result={}
    with torch.inference_mode():
        for corruption in corruptions:
            probs=[];labels_all=[];count=0
            for batch_index,(images,labels) in enumerate(loader):
                if max_batches is not None and batch_index>=max_batches:break
                transformed=perturb_images(images.to(device),corruption,severity=severity,
                    seed=seed+batch_index*1009)
                probs.append(torch.softmax(model(transformed),dim=1).cpu().double())
                labels_all.append(labels.cpu());count+=labels.numel()
            if not probs:continue
            probability=torch.cat(probs);labels=torch.cat(labels_all)
            confidence,prediction=probability.max(dim=1)
            entropy=predictive_entropy(probability)
            result[corruption]={"severity":severity,"sample_count":count,
                "accuracy":float(prediction.eq(labels).double().mean()),
                "mean_confidence":float(confidence.mean()),"mean_entropy":float(entropy.mean()),
                "uncertain_prediction_fraction":float((entropy>=math.log(probability.shape[1])*.7).double().mean())}
    return {"schema_version":CALIBRATION_SCHEMA_VERSION,"dataset":"validation",
        "results":result,"uncertainty_is_not_guaranteed_ood_detection":True}


def write_reliability_diagram(calibration_report,path):
    bins=calibration_report.get("temperature_scaled_metrics",{}).get("reliability_bins",[])
    size=440;margin=48;plot=344
    def xy(x,y):return margin+x*plot,margin+(1-y)*plot
    circles=[];gaps=[]
    for item in bins:
        if not item.get("count"):continue
        x,y=xy(item["mean_confidence"],item["accuracy"])
        circles.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" fill="#2878b5"/>')
        x1,y1=xy(item["mean_confidence"],item["accuracy"])
        x2,y2=xy(item["mean_confidence"],item["mean_confidence"])
        gaps.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="#dc6b39"/>')
    target=Path(path);target.parent.mkdir(parents=True,exist_ok=True)
    svg=(f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {size} {size}">'
        '<rect width="100%" height="100%" fill="white"/><text x="220" y="24" text-anchor="middle">Reliability diagram (validation)</text>'
        f'<line x1="{margin}" y1="{margin+plot}" x2="{margin+plot}" y2="{margin+plot}" stroke="black"/>'
        f'<line x1="{margin}" y1="{margin}" x2="{margin}" y2="{margin+plot}" stroke="black"/>'
        f'<line x1="{margin}" y1="{margin+plot}" x2="{margin+plot}" y2="{margin}" stroke="#aaa" stroke-dasharray="5 4"/>'
        +"".join(gaps)+"".join(circles)
        +'<text x="220" y="425" text-anchor="middle">Mean confidence</text><text x="14" y="220" transform="rotate(-90 14 220)" text-anchor="middle">Observed accuracy</text></svg>')
    target.write_text(svg,encoding="utf-8")
    return str(target)
