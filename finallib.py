import numpy as np
from scipy.special import erfc


def log_likelihood_ratio(x, mu0, S0, mu1, S1):
    """Compute log(f(x|H1) / f(x|H0))."""

    x = np.asarray(x)
    mu0 = np.asarray(mu0)
    mu1 = np.asarray(mu1)

    inv_S0 = np.linalg.inv(S0)
    inv_S1 = np.linalg.inv(S1)

    logdet0 = np.linalg.slogdet(S0)[1]
    logdet1 = np.linalg.slogdet(S1)[1]

    diff0 = x - mu0
    diff1 = x - mu1

    quad0 = np.einsum(
        "...i,ij,...j->...", diff0, inv_S0, diff0
    )

    quad1 = np.einsum(
        "...i,ij,...j->...", diff1, inv_S1, diff1
    )

    return 0.5 * (quad0 - quad1 + logdet0 - logdet1)


def linear_discriminant(x, mu0, mu1, S):
    """Compute the equal-covariance log-likelihood ratio."""

    x = np.asarray(x)
    mu0 = np.asarray(mu0)
    mu1 = np.asarray(mu1)

    w = np.linalg.solve(S, mu1 - mu0)
    tau = 0.5 * w @ (mu1 + mu0)

    return x @ w - tau


def roc_curve_from_scores(s0, s1):
    """Compute an empirical ROC curve and its AUC."""

    s0 = np.asarray(s0).ravel()
    s1 = np.asarray(s1).ravel()

    n0 = len(s0)
    n1 = len(s1)

    # Pool scores and assign class labels
    scores = np.concatenate((s0, s1))
    labels = np.concatenate((np.zeros(n0), np.ones(n1)))

    # Sort scores from highest to lowest
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    sorted_labels = labels[order]

    # Count cumulative true and false positives
    tp = np.cumsum(sorted_labels)
    fp = np.cumsum(1 - sorted_labels)

    # Group equal scores to handle ties
    distinct = np.r_[
        np.where(np.diff(sorted_scores) != 0)[0],
        len(sorted_scores) - 1
    ]

    # Calculate detection and false alarm probabilities
    pd = np.r_[0.0, tp[distinct] / n1]
    pfa = np.r_[0.0, fp[distinct] / n0]

    # Calculate area under the ROC curve
    auc = np.trapezoid(pd, pfa)

    return pfa, pd, auc


def q_function(x):
    """Compute the Gaussian Q function."""

    x = np.asarray(x)

    return 0.5 * erfc(x / np.sqrt(2))


def empirical_error_rate(decisions, truth):
    """Compute the fraction of incorrect decisions."""

    decisions = np.asarray(decisions)
    truth = np.asarray(truth)

    if decisions.shape != truth.shape:
        raise ValueError("Decisions and truth must have the same shape.")

    return float(np.mean(decisions != truth))