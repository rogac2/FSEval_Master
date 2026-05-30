import numpy as np
from scipy.spatial.distance import pdist
from sklearn.manifold import trustworthiness
from sklearn.neighbors import NearestNeighbors
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression


def sammon_stress_eval(X_orig, X_sub, y):
    '''
    Calcualtes the Sammon stress function.
    '''
    #Calculating pairwise distances
    d_orig = pdist(X_orig)
    d_sub = pdist(X_sub)

    #If max of d_sub is 0
    max_sub = np.max(d_sub)
    if max_sub == 0:
        return 1.0

    #Normalization
    d_orig = d_orig/np.max(d_orig)
    d_sub = d_sub/max_sub

    #Handling 0 distances
    d_orig = np.maximum(d_orig, 1e-13)

    #Alpha definition
    alpha = 1.0/np.sum(d_orig)

    #Calculating error
    error = np.sum(((d_orig-d_sub)**2)/d_orig)

    stress = alpha*error

    return float(stress)


def kruskal_stress_eval(X_orig, X_sub, y):
    '''
    Calcualtes the Kruskal stress function.
    '''
    
    #Get distances
    d_orig = pdist(X_orig)
    d_sub = pdist(X_sub)

    #Calculate the regression
    iso_reg = IsotonicRegression(increasing=True, out_of_bounds='clip').fit_transform(d_orig, d_sub)

    #Equation values
    nominator = np.sum(np.square(d_sub-iso_reg))
    denominator = np.sum(np.square(d_sub))

    if denominator == 0:
        return 1.0
    
    #Stress
    stress = np.sqrt(nominator/denominator)

    return float(stress)


def trustworthiness_eval(X_orig, X_sub, y):
    '''
    Calcualtes the trustworhtiness.
    '''
    #Return 1.0 for under 5 NN
    if X_orig.shape[0] <= 5:
        return 1.0
        
    #sklearn trustworhiness with 5 NN
    return trustworthiness(X_orig, X_sub, n_neighbors=5)


def continuity_eval(X_orig, X_sub, y):
    '''
    Calcualtes the continuity.
    '''
    #Return 1.0 for under 5 NN
    if X_orig.shape[0] <= 5:
        return 1.0
        
    #sklearn trustworthiness with arguments swapped
    return trustworthiness(X_sub, X_orig, n_neighbors=5)


def spearman_eval(X_orig, X_sub, y):
    '''
    Calculates spearman correlation
    '''
    #Calcualte distances
    d_orig = pdist(X_orig)
    d_sub = pdist(X_sub)

    #Spearman
    corr, _ = spearmanr(d_orig, d_sub)

    if np.isnan(corr):
        return 0.0
    
    return corr


def lcmc_eval(X_orig, X_sub, y):
    '''
    Calculates Local Continuity Meta-Criterion
    '''
    n = X_orig.shape[0]
    k = 5

    if n <= k + 1:
        return 1.0
    
    #Get the nieghbours for X_orig and X_sub
    nn_orig = NearestNeighbors(n_neighbors=k+1)
    nn_orig.fit(X_orig)
    nn_sub = NearestNeighbors(n_neighbors=k+1)
    nn_sub.fit(X_sub)

    #Get the indexes
    _, orig_indices = nn_orig.kneighbors(X_orig)
    _, sub_indices = nn_sub.kneighbors(X_sub)
    #Remove the point as its neighbour
    orig_indices = orig_indices[:, 1:] 
    sub_indices = sub_indices[:, 1:]

    #Checking the intersections
    overlap = sum(len(np.intersect1d(orig_indices[i], sub_indices[i])) for i in range(n))
    
    #The Qnx - fraction of preserved neigbours
    Qnx = overlap / (n * k)

    #The LCMC
    lcmc = Qnx - (k / (n - 1))
    
    #The normalization to [0,1]
    lcmc_norm = lcmc / (1 + (k / (1 - n)))

    return float(max(0.0, lcmc_norm))