"""CPU-only validation threshold, calibration, and conservative ensemble search.

Only validation labels belong in these functions. Never supply test labels.
"""
import numpy as np
from .metrics import calibrate, calibrate_exact, score, with_none
from sklearn.model_selection import GroupKFold


def validate_probabilities(probabilities, y):
    p = np.asarray(probabilities, dtype=np.float64)
    if p.shape != np.asarray(y).shape or not np.isfinite(p).all():
        raise ValueError('Invalid probability shape or non-finite values')
    if np.any((p < 0) | (p > 1)):
        raise ValueError('Probabilities must be in [0, 1]')
    return p


def transform(probabilities, temperature=1.0):
    p = np.clip(probabilities, 1e-7, 1 - 1e-7)
    logits = (np.log(p) - np.log1p(-p)) / temperature
    return 1 / (1 + np.exp(-logits))


def micro(y, pred):
    gold, predicted = with_none(y).astype(bool), with_none(pred).astype(bool)
    return float(2 * (gold & predicted).sum() / (gold.sum() + predicted.sum()))


def optimize(y, probabilities,global_calibrator=calibrate):
    p = validate_probabilities(probabilities, y)
    # Temperature is fitted to validation log-loss, then thresholds to F1.
    temperatures = [1.0, 0.75, 1.25, 1.5, 2.0]
    def log_loss(t):
        q = np.clip(transform(p, t), 1e-7, 1 - 1e-7)
        return float(-(y * np.log(q) + (1-y) * np.log1p(-q)).mean())
    temperature = min(temperatures, key=log_loss)
    candidates = []
    for t in dict.fromkeys([1.0, temperature]):
        q = transform(p, t)
        global_result, _ = global_calibrator(y, q)
        global_threshold = global_result['threshold']
        base = dict(temperature=t, **global_result)
        base['method'] = 'global'
        candidates.append(base)
        thresholds = np.full(y.shape[1], global_threshold)
        # Shrink towards the global threshold; leave unsupported labels alone.
        for j in range(y.shape[1]):
            positives = int(y[:, j].sum())
            if positives < 8 or len(y) - positives < 8:
                continue
            best_value = micro(y, q >= thresholds)
            best_threshold = thresholds[j]
            shrinkage = positives / (positives + 30.0)
            for raw in np.linspace(max(0.02, global_threshold-.25),
                                   min(.95, global_threshold+.25), 15):
                trial = thresholds.copy()
                trial[j] = global_threshold + shrinkage * (raw-global_threshold)
                value = micro(y, q >= trial) - .002 * abs(trial[j]-global_threshold)
                if value > best_value + 1e-9:
                    best_value, best_threshold = value, trial[j]
            thresholds[j] = best_threshold
        result = score(y, q >= thresholds)
        # Require a material validation gain before accepting more parameters.
        if result['micro_f1'] > global_result['micro_f1'] + .005:
            candidates.append(dict(method='regularized_per_label', temperature=t,
                                   threshold=thresholds.tolist(), **result))
    best = max(candidates, key=lambda c: (c['micro_f1'], c['method']=='global', c['temperature']==1))
    return best, candidates


def calibration_splits(groups):
    groups=np.asarray(groups)
    count=len(np.unique(groups))
    if count<2:
        raise ValueError('Article-grouped calibration requires at least two article groups')
    return list(GroupKFold(n_splits=min(4,count)).split(np.zeros(len(groups)),groups=groups))


def _strategy_recipe(candidates,strategy):
    per_label=strategy.startswith('per_label')
    temperature=strategy.endswith('temperature')
    pool=[c for c in candidates if (c.get('temperature',1.)!=1.)==temperature]
    if not pool:
        pool=[c for c in candidates if c.get('temperature',1.)==1.]
    desired=[c for c in pool if (c['method']=='regularized_per_label')==per_label]
    if not desired:
        desired=[c for c in pool if c['method']=='global']
    return max(desired,key=lambda c:c['micro_f1'])


def optimize_robust(y,probabilities,groups):
    """Choose calibration complexity on held-out validation article groups.

    Full-validation fitted thresholds are exported for inference. Candidate
    selection scores are out-of-fold calibration scores, so an in-sample
    per-label threshold gain cannot alone win model selection.
    """
    p=validate_probabilities(probabilities,y)
    strategies=['global','global_temperature','per_label','per_label_temperature']
    predictions={name:np.zeros_like(y,dtype=bool) for name in strategies}
    folds=calibration_splits(groups)
    for train,heldout in folds:
        _,candidates=optimize(y[train],p[train],calibrate_exact)
        for strategy in strategies:
            recipe=_strategy_recipe(candidates,strategy)
            predictions[strategy][heldout]=apply(p[heldout],recipe)
    trials=[dict(strategy=name,**score(y,predictions[name])) for name in strategies]
    best=max(trials,key=lambda c:c['micro_f1'])
    # Prefer a simpler strategy if it is within half a percentage point.
    chosen=next(c for c in trials if c['micro_f1']>=best['micro_f1']-.005)
    _,full_candidates=optimize(y,p,calibrate_exact)
    fitted=dict(_strategy_recipe(full_candidates,chosen['strategy']))
    full_scores=score(y,apply(p,fitted))
    fitted.update({k:v for k,v in chosen.items() if k!='strategy'})
    fitted.update(calibration_strategy=chosen['strategy'],calibration_folds=len(folds),
                  selection_basis='article_grouped_calibration_cv',full_validation_scores=full_scores)
    return fitted,trials


def global_epoch_score(y,probabilities,groups):
    """Select epochs with a threshold fitted on other validation articles."""
    p=validate_probabilities(probabilities,y)
    predictions=np.zeros_like(y,dtype=bool)
    for train,heldout in calibration_splits(groups):
        fitted,_=calibrate_exact(y[train],p[train])
        predictions[heldout]=p[heldout]>=fitted['threshold']
    fitted,_=calibrate_exact(y,p)
    fitted.update(score(y,predictions))
    fitted['selection_basis']='article_grouped_global_calibration_cv'
    return fitted


def apply(probabilities, recipe):
    return transform(probabilities, recipe.get('temperature', 1.0)) >= np.asarray(recipe['threshold'])


def select_ensemble(y, predictions,groups=None,fitter=None):
    """Greedy weighted averaging; reject members without >=.002 F1 gain."""
    if not predictions:
        raise ValueError('No compatible validation predictions available')
    candidates = []
    fit=fitter or (lambda p:optimize_robust(y,p,groups) if groups is not None else optimize(y,p))
    for name, p in predictions.items():
        recipe, trials = fit(p)
        candidates.append(dict(members=[name], weights=[1.0], **recipe, threshold_trials=trials))
    best = max(candidates, key=lambda c: c['micro_f1'])
    remaining = [name for name in predictions if name not in best['members']]
    for _ in range(2):
        trial_best = best
        average = sum(w * predictions[n] for n, w in zip(best['members'], best['weights']))
        for name in remaining:
            for fraction in [.25, .5, .75]:
                mixed = (1-fraction)*average + fraction*predictions[name]
                # Apply the same threshold search to singles and mixtures.
                # A global-only screen can reject an ensemble whose regularized
                # per-label thresholds outperform the optimized single model.
                recipe, trials = fit(mixed)
                candidate = dict(members=best['members']+[name],
                                 weights=[w*(1-fraction) for w in best['weights']]+[fraction],
                                 **recipe, threshold_trials=trials)
                candidates.append(candidate)
                if candidate['micro_f1'] > trial_best['micro_f1'] + .002:
                    trial_best = candidate
        if trial_best is best:
            break
        best = trial_best
        remaining = [name for name in predictions if name not in best['members']]
    return best, candidates
