# -*- coding: utf-8 -*-
"""Vendored numerical engine for Supervised Integrative Biclustering (SIB).

This module is the optimised PyTorch backend of SIB, a supervised, low-rank
integrative factorisation model that jointly identifies subsets of samples
(biclusters) and the sparse, view-specific feature loadings that characterise
them, while using a sample-level outcome ``y`` to guide discovery. One or more
molecular-data views may be supplied, enabling both single-view and integrative
analyses. The outcome observation model is configurable per view: Gaussian,
binomial, Poisson, and negative-binomial families are supported (see
``g_func_assign``).

Fitting solves a penalised low-rank factorisation by projected gradient descent:
sample memberships and feature loadings are updated under simplex / sparsity
constraints, with an L1-style penalty ``lambda_v`` controlling loading sparsity
and ``rho`` balancing outcome supervision against data reconstruction. Relative
to the reference SIB code, this implementation replaces row-wise simplex
projections and element-wise thresholding with batched tensor operations, fuses
objective evaluations, updates parameters in place, and avoids repeated tensor
allocation and NumPy--PyTorch conversion. The update equations are unchanged, so
results stay numerically consistent with the reference algorithm; the speed-up
comes from the implementation, not the math.

Origin and usage
----------------
The code was exported from a research notebook and is kept here as an internal,
vendored engine: most functions are low-level numerical kernels and are not
intended to be called directly. Library users should use the package's public
wrappers instead -- :func:`sib_py_fast.train`, :func:`sib_py_fast.predict`, and
:func:`sib_py_fast.summary` -- which provide a stable, documented interface over
the engine entry points (``solve_bicluster_v0`` /
``solve_bicluster_v0_change_lambda`` for fitting, ``predict_uw`` for
out-of-sample inference, and ``assign_sample_cluster`` / ``assign_var_cluster``
for summarisation).

Attribution
-----------
Adapted from the Python engine of the ``SupervisedIntegrativeBic`` R package by
Kaifeng Yang, Thierry Chekouo and Sandra E. Safo
(https://github.com/KevenY/SupervisedIntegrativeBiclustering), used with the
authors' permission. Modified by Yannick Biehl (2026): batched tensor
operations, in-place parameter updates and fused objective evaluations.
Method: Yang, Chekouo & Safo (2025), "Supervised Integrative Biclustering with
applications to Alzheimer's Disease", arXiv:2505.04830.
"""

import numpy
import torch
import math
import datetime
import time
import random
import itertools
import pandas as pd
from joblib import Parallel, delayed, cpu_count
from scipy import special

# r=0 is just to hold space. No meaning
def gaussian_func(x, r=0):
  return torch.mul(x,x)/2

def binom_func(x, r=0):
  # softplus(x) == log(1+exp(x)), single fused kernel, numerically stable for large x.
  return torch.nn.functional.softplus(x)

def poisson_func(x, r=0):
  return torch.exp(x)

# add negative binomial
def negative_binom_func(x, r):
  return -r*torch.log(1-torch.exp(x))

def g_func_assign(dist_name):
  if dist_name == "Gaussian":
    g_func = gaussian_func
  elif dist_name == "Binomial":
    g_func = binom_func
  elif dist_name == "Poisson":
    g_func = poisson_func
  elif dist_name == "Negative Binomial":
    g_func = negative_binom_func

  return g_func

def obj_func(X,y,u,v,w,beta,mu, rho=0.5, r_x=[0], r_y=0, X_dist = ["Gaussian"], y_dist = "Gaussian"):
  if len(X_dist) !=1 and len(X_dist) != len(X):
    raise ValueError("results: length of X_dist must be either one or the same as X")

  if len(r_x) !=1 and len(r_x) != len(X):
    raise ValueError("results: length of r_x must be either one or the same as X. Skip r_x if none of your X_dist is Negative Binomial")

  if len(X_dist) == 1:
    X_dist = X_dist*len(X)

  if len(r_x) == 1:
    r_x = r_x*len(X)

  valid = ["Gaussian", "Binomial", "Poisson", "Negative Binomial"]
  if any([X_dist_1 not in valid for X_dist_1 in X_dist]):
    raise ValueError("results: X_dist must be one of %r." % valid)

  if y_dist not in valid:
    raise ValueError("results: y_dist must be one of %r." % valid)

  if any([X_dist_1 == "Negative Binomial" and r_x_1 <= 0 for X_dist_1, r_x_1 in zip(X_dist,r_x)]):
    raise ValueError("results: r_x must be positive when X_dist is Negative Binomial")
  if y_dist == "Negative Binomial" and r_y <=0:
    raise ValueError("results: r_y must be positive when y_dist is Negative Binomial")

  gx_func = [g_func_assign(X_dist_1) for X_dist_1 in X_dist]
  gy_func = g_func_assign(y_dist)

  nob = u.shape[0]
  def psix_func(v_1,mu_1):
    return(torch.matmul(torch.ones(nob,1),torch.reshape(mu_1,(1,-1))) + torch.matmul(u*w,torch.transpose(v_1,0,1)))
  psia = [psix_func(v_1,mu_1) for v_1,mu_1 in zip(v,mu)]
  psiy_fit = torch.reshape(torch.matmul(w,beta), (-1,1))
  def lx_func(x_1,psi_1,r_1, gx_func_1):
    return(torch.mean(-torch.mul(x_1,psi_1)+gx_func_1(psi_1,r_1)))
  lx = [lx_func(x_1,psi_1,r_1,gx_func_1) for x_1,psi_1,r_1,gx_func_1 in zip(X,psia,r_x,gx_func)]
  ly = torch.mean(-torch.mul(torch.reshape(y,(-1,1)),psiy_fit)+gy_func(psiy_fit,r_y))
  # print(sum(lx))
  # print(ly)
  return(rho*sum(lx)+(1-rho)*ly)

# Fast variant used inside the solve_bicluster inner loops. Takes pre-resolved
# gx_func list and a pre-reshaped y column; skips argument validation and the
# per-call g_func dispatch (solver entry points already validated). Uses
# broadcasting instead of torch.matmul(ones, mu_row) — same tensor, no alloc.
def _obj_func_fast(X, y_col, u, v, w, beta, mu, rho, r_x, r_y, gx_func, gy_func):
  uw = u * w
  lx_sum = None
  for X_d, v_d, mu_d, r_d, gx in zip(X, v, mu, r_x, gx_func):
    # addmm fuses the mu_d bias-add with the uw @ v_d.T matmul into a single BLAS gemm,
    # avoiding the intermediate allocation of the matmul result.
    psi = torch.addmm(mu_d.view(1, -1), uw, v_d.transpose(0, 1))
    term = torch.mean(-X_d * psi + gx(psi, r_d))
    lx_sum = term if lx_sum is None else lx_sum + term
  psiy_fit = torch.matmul(w, beta).view(-1, 1)
  ly = torch.mean(-y_col * psiy_fit + gy_func(psiy_fit, r_y))
  return rho * lx_sum + (1 - rho) * ly

def _ll_func_fast(X, y_col, u, v, w, beta, mu, rho, r_x, r_y, gx_func, gy_func):
  """Evaluate the sum-scale SIB objective without repeated setup."""
  uw = u * w
  lx_sum = None
  for X_d, v_d, mu_d, r_d, gx in zip(X, v, mu, r_x, gx_func):
    psi = torch.addmm(mu_d.view(1, -1), uw, v_d.transpose(0, 1))
    term = torch.sum(-X_d * psi + gx(psi, r_d))
    lx_sum = term if lx_sum is None else lx_sum + term
  psiy_fit = torch.matmul(w, beta).view(-1, 1)
  ly = torch.sum(-y_col * psiy_fit + gy_func(psiy_fit, r_y))
  return rho * lx_sum + (1 - rho) * ly

def _obj_func_v3_fast(X, y_col, u, v, w, beta, mu, X_e, rho, r_x, r_y, gx_func, gy_func):
  """Evaluate the added-covariate mean objective without repeated setup."""
  uw = u * w
  lx_sum = None
  for X_d, v_d, mu_d, r_d, gx in zip(X, v, mu, r_x, gx_func):
    psi = torch.addmm(mu_d.view(1, -1), uw, v_d.transpose(0, 1))
    term = torch.mean(-X_d * psi + gx(psi, r_d))
    lx_sum = term if lx_sum is None else lx_sum + term
  if X_e is not None:
    ncom = w.shape[1]
    psiy_fit = (torch.matmul(w, beta[:ncom]) + torch.matmul(X_e, beta[ncom:])).view(-1, 1)
  else:
    psiy_fit = torch.matmul(w, beta).view(-1, 1)
  ly = torch.mean(-y_col * psiy_fit + gy_func(psiy_fit, r_y))
  return rho * lx_sum + (1 - rho) * ly

def obj_func_v3(X,y,u,v,w,beta,mu, X_e=None, rho=0.5, r_x=[0], r_y=0, X_dist = ["Gaussian"], y_dist = "Gaussian"):
  if len(X_dist) !=1 and len(X_dist) != len(X):
    raise ValueError("results: length of X_dist must be either one or the same as X")

  if len(r_x) !=1 and len(r_x) != len(X):
    raise ValueError("results: length of r_x must be either one or the same as X. Skip r_x if none of your X_dist is Negative Binomial")

  if len(X_dist) == 1:
    X_dist = X_dist*len(X)

  if len(r_x) == 1:
    r_x = r_x*len(X)

  valid = ["Gaussian", "Binomial", "Poisson", "Negative Binomial"]
  if any([X_dist_1 not in valid for X_dist_1 in X_dist]):
    raise ValueError("results: X_dist must be one of %r." % valid)

  if y_dist not in valid:
    raise ValueError("results: y_dist must be one of %r." % valid)

  if any([X_dist_1 == "Negative Binomial" and r_x_1 <= 0 for X_dist_1, r_x_1 in zip(X_dist,r_x)]):
    raise ValueError("results: r_x must be positive when X_dist is Negative Binomial")
  if y_dist == "Negative Binomial" and r_y <=0:
    raise ValueError("results: r_y must be positive when y_dist is Negative Binomial")

  gx_func = [g_func_assign(X_dist_1) for X_dist_1 in X_dist]
  gy_func = g_func_assign(y_dist)

  nob = u.shape[0]
  ncom = u.shape[1]
  def psix_func(v_1,mu_1):
    return(torch.matmul(torch.ones(nob,1),torch.reshape(mu_1,(1,-1))) + torch.matmul(u*w,torch.transpose(v_1,0,1)))
  psia = [psix_func(v_1,mu_1) for v_1,mu_1 in zip(v,mu)]
  if X_e is not None:
    w_e = torch.cat((w,X_e),1)
  else:
    w_e=w
  psiy_fit = torch.reshape(torch.matmul(w_e,beta), (-1,1))
  def lx_func(x_1,psi_1,r_1, gx_func_1):
    return(torch.mean(-torch.mul(x_1,psi_1)+gx_func_1(psi_1,r_1)))
  lx = [lx_func(x_1,psi_1,r_1,gx_func_1) for x_1,psi_1,r_1,gx_func_1 in zip(X,psia,r_x,gx_func)]
  ly = torch.mean(-torch.mul(torch.reshape(y,(-1,1)),psiy_fit)+gy_func(psiy_fit,r_y))
  # print(sum(lx))
  # print(ly)
  return(rho*sum(lx)+(1-rho)*ly)

def ll_func(X,y,u,v,w,beta,mu, rho=0.5, r_x=[0], r_y=0, X_dist = ["Gaussian"], y_dist = "Gaussian"):
  if len(X_dist) !=1 and len(X_dist) != len(X):
    raise ValueError("results: length of X_dist must be either one or the same as X")

  if len(r_x) !=1 and len(r_x) != len(X):
    raise ValueError("results: length of r_x must be either one or the same as X. Skip r_x if none of your X_dist is Negative Binomial")

  if len(X_dist) == 1:
    X_dist = X_dist*len(X)

  if len(r_x) == 1:
    r_x = r_x*len(X)

  valid = ["Gaussian", "Binomial", "Poisson", "Negative Binomial"]
  if any([X_dist_1 not in valid for X_dist_1 in X_dist]):
    raise ValueError("results: X_dist must be one of %r." % valid)

  if y_dist not in valid:
    raise ValueError("results: y_dist must be one of %r." % valid)

  if any([X_dist_1 == "Negative Binomial" and r_x_1 <= 0 for X_dist_1, r_x_1 in zip(X_dist,r_x)]):
    raise ValueError("results: r_x must be positive when X_dist is Negative Binomial")
  if y_dist == "Negative Binomial" and r_y <=0:
    raise ValueError("results: r_y must be positive when y_dist is Negative Binomial")

  gx_func = [g_func_assign(X_dist_1) for X_dist_1 in X_dist]
  gy_func = g_func_assign(y_dist)

  nob = u.shape[0]
  def psix_func(v_1,mu_1):
    return(torch.matmul(torch.ones(nob,1),torch.reshape(mu_1,(1,-1))) + torch.matmul(u*w,torch.transpose(v_1,0,1)))
  psia = [psix_func(v_1,mu_1) for v_1,mu_1 in zip(v,mu)]
  psiy_fit = torch.reshape(torch.matmul(w,beta), (-1,1))
  def lx_func(x_1,psi_1,r_1, gx_func_1):
    return(torch.sum(-torch.mul(x_1,psi_1)+gx_func_1(psi_1,r_1)))
  lx = [lx_func(x_1,psi_1,r_1,gx_func_1) for x_1,psi_1,r_1,gx_func_1 in zip(X,psia,r_x,gx_func)]
  ly = torch.sum(-torch.mul(torch.reshape(y,(-1,1)),psiy_fit)+gy_func(psiy_fit,r_y))
  # print(sum(lx))
  # print(ly)
  return(rho*sum(lx)+(1-rho)*ly)

def gaussian_generation(psi, sigma):
  nob = psi.shape[0]
  nvar = psi.shape[1]
  return psi +  sigma * torch.randn(nob,nvar)

# sigma is kept here only to hold place. No meaning
def binom_generation(psi, sigma):
  p = torch.exp(psi)/(torch.exp(psi)+1)
  return torch.bernoulli(p)

# sigma is kept here only to hold place. No meaning
def poisson_generation(psi, sigma):
  lambda_poisson = torch.exp(psi)
  return torch.poisson(lambda_poisson)

# sigma is actually r. Use sigma for consistency across generation functions
def negative_binom_generation(psi, sigma):
  p = 1-torch.exp(-torch.abs(psi))-(1E-5)
  m = torch.distributions.negative_binomial.NegativeBinomial(sigma,probs = p)
  return m.sample()

def generation_func_assign(dist_name):
  if dist_name == "Gaussian":
    generation_func = gaussian_generation
  elif dist_name == "Binomial":
    generation_func = binom_generation
  elif dist_name == "Poisson":
    generation_func = poisson_generation
  elif dist_name == "Negative Binomial":
    generation_func = negative_binom_generation

  return generation_func

def data_generation(ncom = 3, nob = 150, nvar = [100]*2, nview = 2, nob_imp = [50,50,50], nvar_imp = [[10,10,10]]*2, S=[27., 20., 15.], beta = [1.,-1.,-5.], sigma = [1], sigmay = 1, X_dist = ["Gaussian"], y_dist = "Gaussian", seed = 12345):

  if len(X_dist) !=1 and len(X_dist) != nview:
    raise ValueError("results: length of X_dist must be either one or the same as number of views")

  if len(sigma) !=1 and len(sigma) != nview:
    raise ValueError("results: length of r_x must be either one or the same as X. Skip r_x if none of your X_dist is Negative Binomial")

  if len(X_dist) == 1:
    X_dist = X_dist*nview

  if len(sigma) == 1:
    sigma = sigma*nview

  valid = ["Gaussian", "Binomial", "Poisson", "Negative Binomial"]
  if any([X_dist_1 not in valid for X_dist_1 in X_dist]):
    raise ValueError("results: X_dist must be one of %r." % valid)

  if y_dist not in valid:
    raise ValueError("results: y_dist must be one of %r." % valid)

  if any([X_dist_1 == "Negative Binomial" and sigma1 <= 0 for X_dist_1, sigma1 in zip(X_dist,sigma)]):
    raise ValueError("results: sigma must be positive when X_dist is Negative Binomial")
  if y_dist == "Negative Binomial" and sigmay <=0:
    raise ValueError("results: sigmay must be positive when y_dist is Negative Binomial")

  generation_x_func = [generation_func_assign(X_dist_1) for X_dist_1 in X_dist]
  generation_y_func = generation_func_assign(y_dist)

  torch.manual_seed(seed)

  # add some criterions to verify inputs:
  # nob == numpy.sum(nob_imp)
  # nvar[d] >= numpy.sum(nvar_imp[d])
  # len(nvar) == len(nvar_imp) == nview
  # len(S) == len(beta) == len(nob_imp) == nvar_imp[d] == ncom

  beta = torch.tensor(beta)

  mu = []
  for d in range(nview):
    mud = torch.randn(nvar[d],1)
    mu.append(mud)

  # each entry of u is from an iid random uniform (0.5,1)
  u = 0.5 + 0.5*torch.rand(nob,ncom)

  # each entry of v1,v2 is from an iid random uniform (0.5,1)
  v_raw = []
  for d in range(nview):

    vd_raw = 0.5 + 0.5*torch.rand(nvar[d],ncom)
    v_raw.append(vd_raw)

  # generate w and gamma randomly
  numpy.random.seed(seed)
  col_inds = []
  row_ind = numpy.split(numpy.random.choice(nob,size=nob,replace=False),numpy.cumsum(nob_imp))
  row_ind.pop()
  #row_ind = numpy.split(numpy.linspace(0,149,150),3)
  for d in range(nview):
    col_ind = numpy.split(numpy.random.choice(nvar[d],size=sum(nvar_imp[d]),replace=False),numpy.cumsum(nvar_imp[d]))
    col_ind.pop()
    #col_ind = numpy.split(numpy.linspace(0,29,30),3)
    col_inds.append(col_ind)



  w = torch.zeros(nob,ncom)
  for k in range(ncom):
    w[row_ind[k],k] = 1

  gamma = []
  for d in range(nview):
    gamma_d = torch.zeros(nvar[d],ncom)
    for k in range(ncom):
      gamma_d[col_inds[d][k],k] = torch.ones(len(col_inds[d][k]))
    gamma.append(gamma_d)

  v = [torch.mul(v1_raw,gamma_1) for v1_raw,gamma_1 in zip(v_raw, gamma)]

  S_tensor = torch.diag(torch.tensor(S))
  psi = [torch.matmul(torch.ones(nob,1), torch.reshape(mu1,(1,-1))) + torch.matmul(torch.matmul((w*u),S_tensor),torch.transpose(v1,0,1)) for v1,mu1 in zip(v,mu)]

  X = [generation_x_func_1(psi1, sigma1) for generation_x_func_1,psi1,sigma1 in zip(generation_x_func,psi,sigma)]
  #X = [psi1 +  sigma * torch.randn(nob,nvar_1) for psi1,nvar_1 in zip(psi,nvar)]

  #beta = torch.tensor([1.,-1.,-5.])
  psiy = torch.reshape(torch.matmul(w,beta),(-1,1))
  #y = psiy + sigmay * torch.randn(nob,1)
  y = generation_y_func(psiy, sigmay)


  u_mat = u.detach().numpy()
  S_mat = S_tensor.detach().numpy()
  v_mat = [v[d].detach().numpy() for d in range(nview)]
  w_mat = w.detach().numpy()
  beta_mat = beta.detach().numpy()
  mu_mat = [mu[d].detach().numpy() for d in range(nview)]
  X_mat = [X[d].detach().numpy() for d in range(nview)]
  y_mat = y.detach().numpy()
  psi_mat = [psi[d].detach().numpy() for d in range(nview)]
  psiy_mat = psiy.detach().numpy()

  return {'u':u_mat, 'S': S_mat, 'v': v_mat, 'w': w_mat, 'beta': beta_mat, 'mu': mu_mat, 'X': X_mat, 'y': y_mat, 'true_rols': row_ind, 'true_cols': col_inds, 'psix':psi_mat, 'psiy':psiy_mat}

def data_generation_v2(ncom = 3, nob = 150, nvar = [100]*2, nvar_e = None, beta_e = None, nview = 2, nob_imp = [50,50,50], nvar_imp = [[10,10,10]]*2, S=[27., 20., 15.], beta = torch.tensor([1.,-1.,-5.]), sigma = [1], sigmay = 1, X_dist = ["Gaussian"], y_dist = "Gaussian", seed = 12345):

  if len(X_dist) !=1 and len(X_dist) != nview:
    raise ValueError("results: length of X_dist must be either one or the same as X")

  if len(sigma) !=1 and len(sigma) != nview:
    raise ValueError("results: length of r_x must be either one or the same as X. Skip r_x if none of your X_dist is Negative Binomial")

  if len(X_dist) == 1:
    X_dist = X_dist*nview

  if len(sigma) == 1:
    sigma = sigma*nview

  valid = ["Gaussian", "Binomial", "Poisson", "Negative Binomial"]
  if any([X_dist_1 not in valid for X_dist_1 in X_dist]):
    raise ValueError("results: X_dist must be one of %r." % valid)

  if y_dist not in valid:
    raise ValueError("results: y_dist must be one of %r." % valid)

  if any([X_dist_1 == "Negative Binomial" and sigma1 <= 0 for X_dist_1, sigma1 in zip(X_dist,sigma)]):
    raise ValueError("results: sigma must be positive when X_dist is Negative Binomial")
  if y_dist == "Negative Binomial" and sigmay <=0:
    raise ValueError("results: sigmay must be positive when y_dist is Negative Binomial")

  generation_x_func = [generation_func_assign(X_dist_1) for X_dist_1 in X_dist]
  generation_y_func = generation_func_assign(y_dist)

  torch.manual_seed(seed)

  # add some criterions to verify inputs:
  # nob == numpy.sum(nob_imp)
  # nvar[d] >= numpy.sum(nvar_imp[d])
  # len(nvar) == len(nvar_imp) == nview
  # len(S) == len(beta) == len(nob_imp) == nvar_imp[d] == ncom

  mu = []
  for d in range(nview):
    mud = torch.randn(nvar[d],1)
    mu.append(mud)

  # each entry of u is from an iid random uniform (0.5,1)
  u = 0.5 + 0.5*torch.rand(nob,ncom)

  # each entry of v1,v2 is from an iid random uniform (0.5,1)
  v_raw = []
  for d in range(nview):

    vd_raw = 0.5 + 0.5*torch.rand(nvar[d],ncom)
    v_raw.append(vd_raw)

  # generate w and gamma randomly
  numpy.random.seed(seed)
  col_inds = []
  row_ind = numpy.split(numpy.random.choice(nob,size=nob,replace=False),numpy.cumsum(nob_imp))
  row_ind.pop()
  #row_ind = numpy.split(numpy.linspace(0,149,150),3)
  for d in range(nview):
    col_ind = numpy.split(numpy.random.choice(nvar[d],size=sum(nvar_imp[d]),replace=False),numpy.cumsum(nvar_imp[d]))
    col_ind.pop()
    #col_ind = numpy.split(numpy.linspace(0,29,30),3)
    col_inds.append(col_ind)



  w = torch.zeros(nob,ncom)
  for k in range(ncom):
    w[row_ind[k],k] = 1

  gamma = []
  for d in range(nview):
    gamma_d = torch.zeros(nvar[d],ncom)
    for k in range(ncom):
      gamma_d[col_inds[d][k],k] = torch.ones(len(col_inds[d][k]))
    gamma.append(gamma_d)

  v = [torch.mul(v1_raw,gamma_1) for v1_raw,gamma_1 in zip(v_raw, gamma)]

  S_tensor = torch.diag(torch.tensor(S))
  psi = [torch.matmul(torch.ones(nob,1), torch.reshape(mu1,(1,-1))) + torch.matmul(torch.matmul((w*u),S_tensor),torch.transpose(v1,0,1)) for v1,mu1 in zip(v,mu)]

  X = [generation_x_func_1(psi1, sigma1) for generation_x_func_1,psi1,sigma1 in zip(generation_x_func,psi,sigma)]
  #X = [psi1 +  sigma * torch.randn(nob,nvar_1) for psi1,nvar_1 in zip(psi,nvar)]

  #beta = torch.tensor([1.,-1.,-5.])
  if nvar_e is not None:
    X_e = 0.5 + 0.5*torch.rand(nob,nvar_e)
    if beta_e is None:
      beta_e = torch.randn(nvar_e)
    beta_all = torch.cat((beta,beta_e),0)
    w_e = torch.cat((w,X_e),1)
  else:
    X_e = None
    w_e = w
    beta_all = beta

  psiy = torch.reshape(torch.matmul(w_e,beta_all),(-1,1))
  #y = psiy + sigmay * torch.randn(nob,1)
  y = generation_y_func(psiy, sigmay)


  u_mat = u.detach().numpy()
  S_mat = S_tensor.detach().numpy()
  v_mat = [v[d].detach().numpy() for d in range(nview)]
  w_mat = w.detach().numpy()
  beta_all_mat = beta_all.detach().numpy()
  mu_mat = [mu[d].detach().numpy() for d in range(nview)]
  X_mat = [X[d].detach().numpy() for d in range(nview)]
  y_mat = y.detach().numpy()
  X_e_mat = X_e.detach().numpy()
  psi_mat = [psi[d].detach().numpy() for d in range(nview)]
  psiy_mat = psiy.detach().numpy()

  return {'u':u_mat, 'S': S_mat, 'v': v_mat, 'w': w_mat, 'beta': beta_all_mat, 'mu': mu_mat, 'X': X_mat, 'y': y_mat, 'X_e': X_e_mat, 'true_rols': row_ind, 'true_cols': col_inds, 'psix':psi_mat, 'psiy':psiy_mat}

"""# Initialize Parameters"""

# n is just to hold place
def gaussian_transformation(x,n=0):
  return x

# n is just to hold place. However, will it be more helpful to make this binomial instead of bernoulli?
def binom_transformation(x,n=1):
  x_new = torch.logit((x+1)/3)
  return x_new

# n is just to hold place
def poisson_transformation(x,n=0):
  x_new = torch.log(x+1)
  return x_new

# n is actually r.
def negative_binom_transformation(x,n):
  x_new_in = (x+1)/(n+x+2)
  x_new = torch.logit(x_new_in)
  return x_new

def transformation_func_assign(dist_name):
  if dist_name == "Gaussian":
    transformation_func = gaussian_transformation
  elif dist_name == "Binomial":
    transformation_func = binom_transformation
  elif dist_name == "Poisson":
    transformation_func = poisson_transformation
  elif dist_name == "Negative Binomial":
    transformation_func = negative_binom_transformation

  return transformation_func

def initialize_pars(X,y, ncom, rho = 0.5, seed = 1729, r_x=[0], r_y=0 , X_dist = ["Gaussian"], y_dist = "Gaussian"):
  if len(X_dist) !=1 and len(X_dist) != len(X):
    raise ValueError("results: length of X_dist must be either one or the same as X")

  if len(r_x) !=1 and len(r_x) != len(X):
    raise ValueError("results: length of r_x must be either one or the same as X. Skip r_x if none of your X_dist is Negative Binomial")

  if len(X_dist) == 1:
    X_dist = X_dist*len(X)

  if len(r_x) == 1:
    r_x = r_x*len(X)

  valid = ["Gaussian", "Binomial", "Poisson", "Negative Binomial"]
  if any([X_dist_1 not in valid for X_dist_1 in X_dist]):
    raise ValueError("results: X_dist must be one of %r." % valid)

  if y_dist not in valid:
    raise ValueError("results: y_dist must be one of %r." % valid)

  if any([X_dist_1 == "Negative Binomial" and r_x_1 <= 0 for X_dist_1, r_x_1 in zip(X_dist,r_x)]):
    raise ValueError("results: r_x must be positive when X_dist is Negative Binomial")
  if y_dist == "Negative Binomial" and r_y <=0:
    raise ValueError("results: r_y must be positive when y_dist is Negative Binomial")

  x_transformation = [transformation_func_assign(X_dist_1) for X_dist_1 in X_dist]
  #y_transformation = transformation_func_assign(y_dist)

  nview = len(X)
  nob = X[0].shape[0]
  def ncol_fun(x):
    return(x.shape[1])
  nvar = [ncol_fun(x) for x in X]
  nvar_grp = numpy.repeat(list(range(nview)), nvar)
  nvar_ind = [numpy.where(nvar_grp==x) for x in list(range(nview))]
  nvar_ind
  X_tranformed = [x_transformation1(X1,r_x1) for x_transformation1,X1,r_x1 in zip(x_transformation, X, r_x)]
  x = torch.cat(X_tranformed,dim=1)
  svd_u,svd_S,svd_v = numpy.linalg.svd(x.detach().numpy(), full_matrices=True)

  torch.manual_seed(seed)
  #w_hat = torch.rand(nob, ncom, requires_grad=True)
  w_hat = torch.ones(nob, ncom, requires_grad=True)
  V_hat_mat = svd_v
  v_hat_mat = [numpy.transpose(numpy.asmatrix(V_hat_mat[list(range(ncom)),:][:,ind_list])) for ind_list in nvar_ind]
  sv_hat_mat = [numpy.matmul(v_hat_mat[d], numpy.diag(svd_S[range(ncom)])) for d in range(nview)]
  v_hat = [torch.tensor(v,requires_grad=True) for v in sv_hat_mat]
  # u_hat_mat = numpy.matmul(svd_u,numpy.diag(svd_S))[:,list(range(ncom))]
  u_hat_mat = svd_u[:,list(range(ncom))]
  u_hat = torch.tensor(u_hat_mat, requires_grad=True)
  # mu_hat = [torch.randn(n, requires_grad=True) for n in nvar]
  mu_hat = [torch.zeros(n, requires_grad=True) for n in nvar]
  #beta_hat = torch.rand(ncom, requires_grad=True)
  beta_hat = torch.zeros(ncom, requires_grad=True)

  return u_hat,v_hat,w_hat,beta_hat,mu_hat, obj_func(X,y,u_hat,v_hat,w_hat,beta_hat,mu_hat, rho = rho, r_x = r_x, r_y = r_y, X_dist = X_dist, y_dist = y_dist)

def initialize_pars_v2(X,y, ncom, X_e = None, rho = 0.5, seed = 1729, r_x=[0], r_y=0 , X_dist = ["Gaussian"], y_dist = "Gaussian"):
  if len(X_dist) !=1 and len(X_dist) != len(X):
    raise ValueError("results: length of X_dist must be either one or the same as X")

  if len(r_x) !=1 and len(r_x) != len(X):
    raise ValueError("results: length of r_x must be either one or the same as X. Skip r_x if none of your X_dist is Negative Binomial")

  if len(X_dist) == 1:
    X_dist = X_dist*len(X)

  if len(r_x) == 1:
    r_x = r_x*len(X)

  valid = ["Gaussian", "Binomial", "Poisson", "Negative Binomial"]
  if any([X_dist_1 not in valid for X_dist_1 in X_dist]):
    raise ValueError("results: X_dist must be one of %r." % valid)

  if y_dist not in valid:
    raise ValueError("results: y_dist must be one of %r." % valid)

  if any([X_dist_1 == "Negative Binomial" and r_x_1 <= 0 for X_dist_1, r_x_1 in zip(X_dist,r_x)]):
    raise ValueError("results: r_x must be positive when X_dist is Negative Binomial")
  if y_dist == "Negative Binomial" and r_y <=0:
    raise ValueError("results: r_y must be positive when y_dist is Negative Binomial")

  x_transformation = [transformation_func_assign(X_dist_1) for X_dist_1 in X_dist]
  #y_transformation = transformation_func_assign(y_dist)

  nview = len(X)
  nob = X[0].shape[0]
  def ncol_fun(x):
    return(x.shape[1])
  nvar = [ncol_fun(x) for x in X]
  nvar_grp = numpy.repeat(list(range(nview)), nvar)
  nvar_ind = [numpy.where(nvar_grp==x) for x in list(range(nview))]
  nvar_ind
  X_tranformed = [x_transformation1(X1,r_x1) for x_transformation1,X1,r_x1 in zip(x_transformation, X, r_x)]
  x = torch.cat(X_tranformed,dim=1)
  svd_u,svd_S,svd_v = numpy.linalg.svd(x.detach().numpy(), full_matrices=True)

  torch.manual_seed(seed)
  #w_hat = torch.rand(nob, ncom, requires_grad=True)
  w_hat = torch.ones(nob, ncom, requires_grad=True)
  V_hat_mat = svd_v
  v_hat_mat = [numpy.transpose(numpy.asmatrix(V_hat_mat[list(range(ncom)),:][:,ind_list])) for ind_list in nvar_ind]
  sv_hat_mat = [numpy.matmul(v_hat_mat[d], numpy.diag(svd_S[range(ncom)])) for d in range(nview)]
  v_hat = [torch.tensor(v,requires_grad=True) for v in sv_hat_mat]
  # u_hat_mat = numpy.matmul(svd_u,numpy.diag(svd_S))[:,list(range(ncom))]
  u_hat_mat = svd_u[:,list(range(ncom))]
  u_hat = torch.tensor(u_hat_mat, requires_grad=True)
  # mu_hat = [torch.randn(n, requires_grad=True) for n in nvar]
  mu_hat = [torch.zeros(n, requires_grad=True) for n in nvar]
  #beta_hat = torch.rand(ncom, requires_grad=True)
  if X_e is not None:
    n_total = ncom + X_e.shape[1]
  else:
    n_total = ncom
  beta_hat = torch.zeros(n_total, requires_grad=True)

  return u_hat,v_hat,w_hat,beta_hat,mu_hat, obj_func_v3(X,y,u_hat,v_hat,w_hat,beta_hat,mu_hat, X_e=X_e, rho = rho, r_x = r_x, r_y = r_y, X_dist = X_dist, y_dist = y_dist)

"""# Optimize with PGD"""

def all_zero(mat):
  return (mat == 0).all(dim=0).any()
#  return torch.sum(abs(mat))==0

def prob_simp_n(v,n):
  D = len(v)
  u = numpy.sort(v)[::-1]
  utemp = (n-numpy.cumsum(u))*(1/numpy.arange(1,D+1))
  rho = numpy.max(numpy.where(u + utemp > 0)) + 1
  lambda_1 = (n - numpy.sum(u[:rho])) * (1 / rho)
  x = [max(v_1 + lambda_1, 0) for v_1 in v]
  return(x)

def soft_thresholding(l,lambda_1):
  k = 0
  if l>lambda_1:
    k = l-lambda_1
  elif l< -lambda_1:
    k = l+lambda_1
  return(k)

soft_thresholding_vectorize = numpy.vectorize(soft_thresholding, otypes=[float])

# Batched simplex projection: project each row of W onto {x: x>=0, sum(x)=n}.
# Mathematically identical to applying prob_simp_n row-by-row (Duchi et al.),
# but stays in torch and avoids Python loop over rows + per-row torch.tensor.
def prob_simp_rows(W, n=1):
  u, _ = torch.sort(W, dim=1, descending=True)
  D = W.shape[1]
  rng = torch.arange(1, D + 1, dtype=W.dtype, device=W.device)
  cssv = torch.cumsum(u, dim=1)
  # rho = largest index j (1-based) with u_j + (n - cumsum_j)/j > 0
  cond = (u + (n - cssv) / rng) > 0
  rho = cond.to(torch.long).sum(dim=1, keepdim=True)          # (N,1), values in [1, D]
  # lambda_row = (n - sum_{k<=rho} u_k) / rho
  sum_to_rho = cssv.gather(1, rho - 1)
  lam = (n - sum_to_rho) / rho.to(W.dtype)
  return torch.clamp(W + lam, min=0.0)

# Elementwise soft threshold on a torch tensor. Mathematically identical to
# soft_thresholding applied elementwise (numpy.vectorize version), but native
# torch so we do not need detach/numpy/wrap round-trips. `thr` can be a scalar
# or any tensor broadcastable to x's shape.
def soft_threshold_torch(x, thr):
  return torch.sign(x) * torch.clamp(torch.abs(x) - thr, min=0.0)

def set_zero_grad(u_hat,v_hat,w_hat,beta_hat,mu_hat):
  if(w_hat.grad is not None):
    w_hat.grad.data.zero_()

  u_hat.grad.data.zero_()

  if(all([v_hat_1.grad is not None for v_hat_1 in v_hat])):
    [v_hat_1.grad.data.zero_() for v_hat_1 in v_hat]
  beta_hat.grad.data.zero_()
  if(all([mu1_hat.grad is not None for mu1_hat in mu_hat])):
    [mu1_hat.grad.data.zero_() for mu1_hat in mu_hat]

def solve_bicluster_v0(X, y, ncom, lambda_v, rho = 0.5, maxit_large = 50000, tol = 1E-5, step = 1E-2, seed = 1729, r_x=[0], r_y=0, X_dist = ["Gaussian"], y_dist = "Gaussian", verbose = False):

  if len(X_dist) !=1 and len(X_dist) != len(X):
    raise ValueError("results: length of X_dist must be either one or the same as X")

  if len(r_x) !=1 and len(r_x) != len(X):
    raise ValueError("results: length of r_x must be either one or the same as X. Skip r_x if none of your X_dist is Negative Binomial")

  if len(X_dist) == 1:
    X_dist = X_dist*len(X)

  if len(r_x) == 1:
    r_x = r_x*len(X)

  valid = ["Gaussian", "Binomial", "Poisson", "Negative Binomial"]
  if any([X_dist_1 not in valid for X_dist_1 in X_dist]):
    raise ValueError("results: X_dist must be one of %r." % valid)

  if y_dist not in valid:
    raise ValueError("results: y_dist must be one of %r." % valid)

  if any([X_dist_1 == "Negative Binomial" and r_x_1 <= 0 for X_dist_1, r_x_1 in zip(X_dist,r_x)]):
    raise ValueError("results: r_x must be positive when X_dist is Negative Binomial")
  if y_dist == "Negative Binomial" and r_y <=0:
    raise ValueError("results: r_y must be positive when y_dist is Negative Binomial")

  nview = len(X)
  X = [torch.tensor(X[d], dtype = torch.float) for d in range(nview)]
  y = torch.tensor(y, dtype = torch.float)

  u_hat,v_hat,w_hat,beta_hat,mu_hat, obj_init = initialize_pars(X, y, ncom, seed = seed, r_x = r_x, X_dist = X_dist)

  # Hoisted loop invariants: dispatch list, reshaped y, and lambda_v coerced to tensors
  # (float32 * float tensors broadcasts correctly). Equivalent to the original code
  # doing these computations inside obj_func on every call.
  gx_func = [g_func_assign(d) for d in X_dist]
  gy_func = g_func_assign(y_dist)
  y_col = torch.reshape(y, (-1, 1))

  loss_record = numpy.zeros(maxit_large+1)
  loss_record[0] = obj_func(X,y,u_hat,v_hat,w_hat,beta_hat,mu_hat, rho = rho, r_x = r_x, r_y = r_y, X_dist = X_dist, y_dist = y_dist)
  rel_change_record = numpy.zeros(maxit_large)

  # Precast v_hat to float32 so the inner loop can update leaves in-place via
  # .data.copy_() without allocating fresh leaf tensors each iteration. The
  # original code lazily casts v_hat to float32 on the first v-step; doing it
  # up-front just shifts the cast out of the hot loop.
  with torch.no_grad():
    for v_1 in v_hat:
      v_1.data = v_1.data.to(torch.float32)

  # Pre-compute the u-step forward for iter 1 at the initial parameters.
  # At the end of each iter, we also compute the u-step forward for iter i+1;
  # that forward's scalar doubles as loss_record[i] (same params), saving one
  # full forward per iteration vs. recomputing loss independently.
  loss_current = _obj_func_fast(X, y_col, u_hat, v_hat, w_hat, beta_hat, mu_hat, rho, r_x, r_y, gx_func, gy_func)

  for i in range(1,maxit_large):

    # --- u step (forward already computed at top of iter, or carried over from previous iter) ---
    loss_current.backward()
    with torch.no_grad():
      u_hat.data.sub_(u_hat.grad, alpha=step)
      u_hat.data.div_(u_hat.data.norm(dim=0, keepdim=True).clamp_min(1e-12))
    set_zero_grad(u_hat,v_hat,w_hat,beta_hat,mu_hat)

    # --- v step (soft threshold, shared scalar lambda per view) ---
    loss_current = _obj_func_fast(X, y_col, u_hat, v_hat, w_hat, beta_hat, mu_hat, rho, r_x, r_y, gx_func, gy_func)
    loss_current.backward()
    with torch.no_grad():
      for v_leaf, lam in zip(v_hat, lambda_v):
        v_nop = v_leaf - step * v_leaf.grad
        v_leaf.data.copy_(soft_threshold_torch(v_nop, lam * step))
    set_zero_grad(u_hat,v_hat,w_hat,beta_hat,mu_hat)

    # --- w step (row-wise simplex projection) ---
    loss_current = _obj_func_fast(X, y_col, u_hat, v_hat, w_hat, beta_hat, mu_hat, rho, r_x, r_y, gx_func, gy_func)
    loss_current.backward()
    with torch.no_grad():
      w_hat.data.copy_(prob_simp_rows(w_hat - step * w_hat.grad, 1))
    set_zero_grad(u_hat,v_hat,w_hat,beta_hat,mu_hat)

    # --- mu step ---
    loss_current = _obj_func_fast(X, y_col, u_hat, v_hat, w_hat, beta_hat, mu_hat, rho, r_x, r_y, gx_func, gy_func)
    loss_current.backward()
    with torch.no_grad():
      for mu_leaf in mu_hat:
        mu_leaf.data.sub_(mu_leaf.grad, alpha=step)
    set_zero_grad(u_hat,v_hat,w_hat,beta_hat,mu_hat)

    # --- beta step ---
    loss_current = _obj_func_fast(X, y_col, u_hat, v_hat, w_hat, beta_hat, mu_hat, rho, r_x, r_y, gx_func, gy_func)
    loss_current.backward()
    with torch.no_grad():
      beta_hat.data.sub_(beta_hat.grad, alpha=step)
    set_zero_grad(u_hat,v_hat,w_hat,beta_hat,mu_hat)

    # --- record + set up next iter's u-step forward (fused) ---
    # The next iter's u-step forward is computed at the current (post-beta-update) params,
    # which are the same params the trailing recording forward would have used. So we compute
    # a single forward and use its scalar value for loss_record[i]; the resulting autograd
    # graph is then consumed by the u-step backward at the top of iter i+1.
    loss_current = _obj_func_fast(X, y_col, u_hat, v_hat, w_hat, beta_hat, mu_hat, rho, r_x, r_y, gx_func, gy_func)
    loss_record[i] = loss_current.detach().item()
    loss_relative_change = abs(loss_record[i] - loss_record[i-1]) / abs(loss_record[i-1])
    rel_change_record[i] = loss_relative_change

    if verbose:
      print("loss function, Relative change", loss_record[i], loss_relative_change)

    if loss_relative_change <= tol:
        print(i)
        print("exit for convergence")
        print([all_zero(v_hat_1) for v_hat_1 in v_hat])
        break

    if any(all_zero(v_hat_1) for v_hat_1 in v_hat):
        print([all_zero(v_hat_1) for v_hat_1 in v_hat])
        print("exit for zeros")
        break

  u_hat_mat = u_hat.detach().numpy()
  v_hat_mat = [v_hat[d].detach().numpy() for d in range(nview)]
  w_hat_mat = w_hat.detach().numpy()
  beta_hat_mat = beta_hat.detach().numpy()
  mu_hat_mat = [mu_hat[d].detach().numpy() for d in range(nview)]

  return {'u': u_hat_mat, 'v': v_hat_mat,'w': w_hat_mat, 'beta': beta_hat_mat, 'mu': mu_hat_mat, 'loss': loss_record, 'loss_change': rel_change_record}

def solve_bicluster_v0_ll(X, y, ncom, lambda_v, rho = 0.5, maxit_large = 50000, tol = 1E-5, step = 1E-2, seed = 1729, r_x=[0], r_y=0, X_dist = ["Gaussian"], y_dist = "Gaussian", verbose = False):

  if len(X_dist) !=1 and len(X_dist) != len(X):
    raise ValueError("results: length of X_dist must be either one or the same as X")

  if len(r_x) !=1 and len(r_x) != len(X):
    raise ValueError("results: length of r_x must be either one or the same as X. Skip r_x if none of your X_dist is Negative Binomial")

  if len(X_dist) == 1:
    X_dist = X_dist*len(X)

  if len(r_x) == 1:
    r_x = r_x*len(X)

  valid = ["Gaussian", "Binomial", "Poisson", "Negative Binomial"]
  if any([X_dist_1 not in valid for X_dist_1 in X_dist]):
    raise ValueError("results: X_dist must be one of %r." % valid)

  if y_dist not in valid:
    raise ValueError("results: y_dist must be one of %r." % valid)

  if any([X_dist_1 == "Negative Binomial" and r_x_1 <= 0 for X_dist_1, r_x_1 in zip(X_dist,r_x)]):
    raise ValueError("results: r_x must be positive when X_dist is Negative Binomial")
  if y_dist == "Negative Binomial" and r_y <=0:
    raise ValueError("results: r_y must be positive when y_dist is Negative Binomial")

  nview = len(X)
  X = [torch.tensor(X[d], dtype = torch.float) for d in range(nview)]
  y = torch.tensor(y, dtype = torch.float)

  u_hat,v_hat,w_hat,beta_hat,mu_hat, obj_init = initialize_pars(X, y, ncom, seed = seed, r_x = r_x, X_dist = X_dist)

  gx_func = [g_func_assign(d) for d in X_dist]
  gy_func = g_func_assign(y_dist)
  y_col = torch.reshape(y, (-1, 1))

  loss_record = numpy.zeros(maxit_large+1)
  loss_record[0] = ll_func(X,y,u_hat,v_hat,w_hat,beta_hat,mu_hat, rho = rho, r_x = r_x, r_y = r_y, X_dist = X_dist, y_dist = y_dist)
  rel_change_record = numpy.zeros(maxit_large)

  with torch.no_grad():
    for v_1 in v_hat:
      v_1.data = v_1.data.to(torch.float32)

  loss_current = _ll_func_fast(X, y_col, u_hat, v_hat, w_hat, beta_hat, mu_hat, rho, r_x, r_y, gx_func, gy_func)

  for i in range(1,maxit_large):

    loss_current.backward()
    with torch.no_grad():
      u_hat.data.sub_(u_hat.grad, alpha=step)
      u_hat.data.div_(u_hat.data.norm(dim=0, keepdim=True).clamp_min(1e-12))
    set_zero_grad(u_hat,v_hat,w_hat,beta_hat,mu_hat)

    loss_current = _ll_func_fast(X, y_col, u_hat, v_hat, w_hat, beta_hat, mu_hat, rho, r_x, r_y, gx_func, gy_func)
    loss_current.backward()
    with torch.no_grad():
      for v_leaf, lam in zip(v_hat, lambda_v):
        v_nop = v_leaf - step * v_leaf.grad
        v_leaf.data.copy_(soft_threshold_torch(v_nop, lam * step))
    set_zero_grad(u_hat,v_hat,w_hat,beta_hat,mu_hat)

    loss_current = _ll_func_fast(X, y_col, u_hat, v_hat, w_hat, beta_hat, mu_hat, rho, r_x, r_y, gx_func, gy_func)
    loss_current.backward()
    with torch.no_grad():
      w_hat.data.copy_(prob_simp_rows(w_hat - step * w_hat.grad, 1))
    set_zero_grad(u_hat,v_hat,w_hat,beta_hat,mu_hat)

    loss_current = _ll_func_fast(X, y_col, u_hat, v_hat, w_hat, beta_hat, mu_hat, rho, r_x, r_y, gx_func, gy_func)
    loss_current.backward()
    with torch.no_grad():
      for mu_leaf in mu_hat:
        mu_leaf.data.sub_(mu_leaf.grad, alpha=step)
    set_zero_grad(u_hat,v_hat,w_hat,beta_hat,mu_hat)

    loss_current = _ll_func_fast(X, y_col, u_hat, v_hat, w_hat, beta_hat, mu_hat, rho, r_x, r_y, gx_func, gy_func)
    loss_current.backward()
    with torch.no_grad():
      beta_hat.data.sub_(beta_hat.grad, alpha=step)
    set_zero_grad(u_hat,v_hat,w_hat,beta_hat,mu_hat)

    loss_current = _ll_func_fast(X, y_col, u_hat, v_hat, w_hat, beta_hat, mu_hat, rho, r_x, r_y, gx_func, gy_func)
    loss_record[i] = loss_current.detach().item()
    loss_relative_change = abs(loss_record[i] - loss_record[i-1]) / abs(loss_record[i-1])
    rel_change_record[i] = loss_relative_change

    if verbose:
      print("loss function, Relative change", loss_record[i], loss_relative_change)

    if loss_relative_change <= tol:
        print(i)
        print("exit for convergence")
        break

    if any(all_zero(v_hat_1) for v_hat_1 in v_hat):
        print("exit for zeros")
        break
  u_hat_mat = u_hat.detach().numpy()
  v_hat_mat = [v_hat[d].detach().numpy() for d in range(nview)]
  w_hat_mat = w_hat.detach().numpy()
  beta_hat_mat = beta_hat.detach().numpy()
  mu_hat_mat = [mu_hat[d].detach().numpy() for d in range(nview)]
  return {'u': u_hat_mat, 'v': v_hat_mat,'w': w_hat_mat, 'beta': beta_hat_mat, 'mu': mu_hat_mat, 'loss': loss_record, 'loss_change': rel_change_record}

def solve_bicluster_v0_change_lambda(X, y, ncom, lambda_v, rho = 0.5, maxit_large = 50000, tol = 1E-5, step = 1E-2, seed = 1729, r_x=[0], r_y=0, X_dist = ["Gaussian"], y_dist = "Gaussian", verbose = False):

  if len(X_dist) !=1 and len(X_dist) != len(X):
    raise ValueError("results: length of X_dist must be either one or the same as X")

  if len(r_x) !=1 and len(r_x) != len(X):
    raise ValueError("results: length of r_x must be either one or the same as X. Skip r_x if none of your X_dist is Negative Binomial")

  if len(X_dist) == 1:
    X_dist = X_dist*len(X)

  if len(r_x) == 1:
    r_x = r_x*len(X)

  valid = ["Gaussian", "Binomial", "Poisson", "Negative Binomial"]
  if any([X_dist_1 not in valid for X_dist_1 in X_dist]):
    raise ValueError("results: X_dist must be one of %r." % valid)

  if y_dist not in valid:
    raise ValueError("results: y_dist must be one of %r." % valid)

  if any([X_dist_1 == "Negative Binomial" and r_x_1 <= 0 for X_dist_1, r_x_1 in zip(X_dist,r_x)]):
    raise ValueError("results: r_x must be positive when X_dist is Negative Binomial")
  if y_dist == "Negative Binomial" and r_y <=0:
    raise ValueError("results: r_y must be positive when y_dist is Negative Binomial")

  nview = len(X)
  X = [torch.tensor(X[d], dtype = torch.float) for d in range(nview)]
  y = torch.tensor(y, dtype = torch.float)

  u_hat,v_hat,w_hat,beta_hat,mu_hat, obj_init = initialize_pars(X, y, ncom, seed = seed, r_x = r_x, X_dist = X_dist)

  # Hoisted loop invariants (see solve_bicluster_v0 for rationale).
  gx_func = [g_func_assign(d) for d in X_dist]
  gy_func = g_func_assign(y_dist)
  y_col = torch.reshape(y, (-1, 1))

  loss_record = numpy.zeros(maxit_large+1)
  loss_record[0] = obj_func(X,y,u_hat,v_hat,w_hat,beta_hat,mu_hat, rho = rho, r_x = r_x, r_y = r_y, X_dist = X_dist, y_dist = y_dist)
  rel_change_record = numpy.zeros(maxit_large)

  # Precast v_hat to float32 for in-place leaf updates; same rationale as solve_bicluster_v0.
  with torch.no_grad():
    for v_1 in v_hat:
      v_1.data = v_1.data.to(torch.float32)

  # Per-component threshold: lambda_v[d] * step, broadcastable against v_hat[d] of shape (nvar_d, ncom).
  # lambda_v is fixed for the whole solve, so build once out of the loop.
  lambda_step_bcast = [v_hat[d].new_tensor(lambda_v[d]).mul_(step).view(1, -1) for d in range(nview)]

  # Pre-compute first u-step forward (see solve_bicluster_v0 for the fused-recording rationale).
  loss_current = _obj_func_fast(X, y_col, u_hat, v_hat, w_hat, beta_hat, mu_hat, rho, r_x, r_y, gx_func, gy_func)

  for i in range(1,maxit_large):

    # --- u step ---
    loss_current.backward()
    with torch.no_grad():
      u_hat.data.sub_(u_hat.grad, alpha=step)
      u_hat.data.div_(u_hat.data.norm(dim=0, keepdim=True).clamp_min(1e-12))
    set_zero_grad(u_hat,v_hat,w_hat,beta_hat,mu_hat)

    # --- v step (per-component lambda: lambda_v[d][k] applies to column k of view d) ---
    loss_current = _obj_func_fast(X, y_col, u_hat, v_hat, w_hat, beta_hat, mu_hat, rho, r_x, r_y, gx_func, gy_func)
    loss_current.backward()
    with torch.no_grad():
      for d, v_leaf in enumerate(v_hat):
        v_nop = v_leaf - step * v_leaf.grad
        v_leaf.data.copy_(soft_threshold_torch(v_nop, lambda_step_bcast[d]))
    set_zero_grad(u_hat,v_hat,w_hat,beta_hat,mu_hat)

    # --- w step (row-wise simplex projection) ---
    loss_current = _obj_func_fast(X, y_col, u_hat, v_hat, w_hat, beta_hat, mu_hat, rho, r_x, r_y, gx_func, gy_func)
    loss_current.backward()
    with torch.no_grad():
      w_hat.data.copy_(prob_simp_rows(w_hat - step * w_hat.grad, 1))
    set_zero_grad(u_hat,v_hat,w_hat,beta_hat,mu_hat)

    # --- mu step ---
    loss_current = _obj_func_fast(X, y_col, u_hat, v_hat, w_hat, beta_hat, mu_hat, rho, r_x, r_y, gx_func, gy_func)
    loss_current.backward()
    with torch.no_grad():
      for mu_leaf in mu_hat:
        mu_leaf.data.sub_(mu_leaf.grad, alpha=step)
    set_zero_grad(u_hat,v_hat,w_hat,beta_hat,mu_hat)

    # --- beta step ---
    loss_current = _obj_func_fast(X, y_col, u_hat, v_hat, w_hat, beta_hat, mu_hat, rho, r_x, r_y, gx_func, gy_func)
    loss_current.backward()
    with torch.no_grad():
      beta_hat.data.sub_(beta_hat.grad, alpha=step)
    set_zero_grad(u_hat,v_hat,w_hat,beta_hat,mu_hat)

    # --- record + set up next iter's u-step forward (fused) ---
    loss_current = _obj_func_fast(X, y_col, u_hat, v_hat, w_hat, beta_hat, mu_hat, rho, r_x, r_y, gx_func, gy_func)
    loss_record[i] = loss_current.detach().item()
    loss_relative_change = abs(loss_record[i] - loss_record[i-1]) / abs(loss_record[i-1])
    rel_change_record[i] = loss_relative_change

    if verbose:
      print("loss function, Relative change", loss_record[i], loss_relative_change)

    if loss_relative_change <= tol:
        print(i)
        print("exit for convergence")
        print([all_zero(v_hat_1) for v_hat_1 in v_hat])
        break

    if any(all_zero(v_hat_1) for v_hat_1 in v_hat):
        print([all_zero(v_hat_1) for v_hat_1 in v_hat])
        print("exit for zeros")
        break
  u_hat_mat = u_hat.detach().numpy()
  v_hat_mat = [v_hat[d].detach().numpy() for d in range(nview)]
  w_hat_mat = w_hat.detach().numpy()
  beta_hat_mat = beta_hat.detach().numpy()
  mu_hat_mat = [mu_hat[d].detach().numpy() for d in range(nview)]

  return {'u': u_hat_mat, 'v': v_hat_mat,'w': w_hat_mat, 'beta': beta_hat_mat, 'mu': mu_hat_mat, 'loss': loss_record, 'loss_change': rel_change_record}

def solve_bicluster_v0_change_lambda_add_cov(X, y, ncom, lambda_v, X_e = None, rho = 0.5, maxit_large = 50000, tol = 1E-5, step = 1E-2, seed = 1729, r_x=[0], r_y=0, X_dist = ["Gaussian"], y_dist = "Gaussian", verbose = False):

  if len(X_dist) !=1 and len(X_dist) != len(X):
    raise ValueError("results: length of X_dist must be either one or the same as X")

  if len(r_x) !=1 and len(r_x) != len(X):
    raise ValueError("results: length of r_x must be either one or the same as X. Skip r_x if none of your X_dist is Negative Binomial")

  if len(X_dist) == 1:
    X_dist = X_dist*len(X)

  if len(r_x) == 1:
    r_x = r_x*len(X)

  valid = ["Gaussian", "Binomial", "Poisson", "Negative Binomial"]
  if any([X_dist_1 not in valid for X_dist_1 in X_dist]):
    raise ValueError("results: X_dist must be one of %r." % valid)

  if y_dist not in valid:
    raise ValueError("results: y_dist must be one of %r." % valid)

  if any([X_dist_1 == "Negative Binomial" and r_x_1 <= 0 for X_dist_1, r_x_1 in zip(X_dist,r_x)]):
    raise ValueError("results: r_x must be positive when X_dist is Negative Binomial")
  if y_dist == "Negative Binomial" and r_y <=0:
    raise ValueError("results: r_y must be positive when y_dist is Negative Binomial")

  nview = len(X)
  X = [torch.tensor(X[d], dtype = torch.float) for d in range(nview)]
  y = torch.tensor(y, dtype = torch.float)
  if X_e is not None and not torch.is_tensor(X_e):
    X_e = torch.tensor(X_e, dtype = torch.float)
  elif X_e is not None:
    X_e = X_e.to(dtype = torch.float)

  u_hat,v_hat,w_hat,beta_hat,mu_hat, obj_init = initialize_pars_v2(X, y, ncom, X_e = X_e, seed = seed, r_x = r_x, X_dist = X_dist)

  gx_func = [g_func_assign(d) for d in X_dist]
  gy_func = g_func_assign(y_dist)
  y_col = torch.reshape(y, (-1, 1))

  loss_record = numpy.zeros(maxit_large+1)
  loss_record[0] = obj_func_v3(X,y,u_hat, v_hat, w_hat, beta_hat, mu_hat, X_e, rho = rho, r_x = r_x, r_y = r_y, X_dist = X_dist, y_dist = y_dist)
  rel_change_record = numpy.zeros(maxit_large)

  with torch.no_grad():
    for v_1 in v_hat:
      v_1.data = v_1.data.to(torch.float32)

  lambda_step_bcast = [v_hat[d].new_tensor(lambda_v[d]).mul_(step).view(1, -1) for d in range(nview)]
  loss_current = _obj_func_v3_fast(X, y_col, u_hat, v_hat, w_hat, beta_hat, mu_hat, X_e, rho, r_x, r_y, gx_func, gy_func)

  for i in range(1,maxit_large):

    loss_current.backward()
    with torch.no_grad():
      u_hat.data.sub_(u_hat.grad, alpha=step)
      u_hat.data.div_(u_hat.data.norm(dim=0, keepdim=True).clamp_min(1e-12))
    set_zero_grad(u_hat,v_hat,w_hat,beta_hat,mu_hat)

    loss_current = _obj_func_v3_fast(X, y_col, u_hat, v_hat, w_hat, beta_hat, mu_hat, X_e, rho, r_x, r_y, gx_func, gy_func)
    loss_current.backward()
    with torch.no_grad():
      for d, v_leaf in enumerate(v_hat):
        v_nop = v_leaf - step * v_leaf.grad
        v_leaf.data.copy_(soft_threshold_torch(v_nop, lambda_step_bcast[d]))
    set_zero_grad(u_hat,v_hat,w_hat,beta_hat,mu_hat)

    loss_current = _obj_func_v3_fast(X, y_col, u_hat, v_hat, w_hat, beta_hat, mu_hat, X_e, rho, r_x, r_y, gx_func, gy_func)
    loss_current.backward()
    with torch.no_grad():
      w_hat.data.copy_(prob_simp_rows(w_hat - step * w_hat.grad, 1))
    set_zero_grad(u_hat,v_hat,w_hat,beta_hat,mu_hat)

    loss_current = _obj_func_v3_fast(X, y_col, u_hat, v_hat, w_hat, beta_hat, mu_hat, X_e, rho, r_x, r_y, gx_func, gy_func)
    loss_current.backward()
    with torch.no_grad():
      for mu_leaf in mu_hat:
        mu_leaf.data.sub_(mu_leaf.grad, alpha=step)
    set_zero_grad(u_hat,v_hat,w_hat,beta_hat,mu_hat)

    loss_current = _obj_func_v3_fast(X, y_col, u_hat, v_hat, w_hat, beta_hat, mu_hat, X_e, rho, r_x, r_y, gx_func, gy_func)
    loss_current.backward()
    with torch.no_grad():
      beta_hat.data.sub_(beta_hat.grad, alpha=step)
    set_zero_grad(u_hat,v_hat,w_hat,beta_hat,mu_hat)

    loss_current = _obj_func_v3_fast(X, y_col, u_hat, v_hat, w_hat, beta_hat, mu_hat, X_e, rho, r_x, r_y, gx_func, gy_func)
    loss_record[i] = loss_current.detach().item()
    loss_relative_change = abs(loss_record[i] - loss_record[i-1]) / abs(loss_record[i-1])
    rel_change_record[i] = loss_relative_change

    if verbose:
      print("loss function, Relative change", loss_record[i], loss_relative_change)

    if loss_relative_change <= tol:
        print(i)
        print("exit for convergence")
        print([all_zero(v_hat_1) for v_hat_1 in v_hat])
        break

    if any(all_zero(v_hat_1) for v_hat_1 in v_hat):
        print([all_zero(v_hat_1) for v_hat_1 in v_hat])
        print("exit for zeros")
        break
  u_hat_mat = u_hat.detach().numpy()
  v_hat_mat = [v_hat[d].detach().numpy() for d in range(nview)]
  w_hat_mat = w_hat.detach().numpy()
  beta_hat_mat = beta_hat.detach().numpy()
  mu_hat_mat = [mu_hat[d].detach().numpy() for d in range(nview)]

  return {'u': u_hat_mat, 'v': v_hat_mat,'w': w_hat_mat, 'beta': beta_hat_mat, 'mu': mu_hat_mat, 'loss': loss_record, 'loss_change': rel_change_record}

"""# Defining Bicluster"""

def sample_cluster_info(w_hat):
  class_info = [numpy.argmax(w_hat[k,:]) for k in range(w_hat.shape[0])]
  return(class_info)

def assign_sample_cluster(w_hat):
  data = sample_cluster_info(w_hat)
  grouped_ids = {}
  for k in range(len(data)):
    class_label = data[k]
    if class_label not in grouped_ids:
      #grouped_ids[class_label] = {'sample': []}
      grouped_ids[class_label] = []
    #grouped_ids[class_label]['sample'].append(k)
    grouped_ids[class_label].append(k)
  return grouped_ids

def assign_var_cluster_overlapping(v_est):
  data = numpy.transpose(numpy.nonzero(v_est))
  return data

def assign_var_cluster_nonoverlapping(v_est):
  v_est_max = v_est.copy()
  for i in range(v_est.shape[0]):
    for j in range(v_est.shape[1]):
      if j != numpy.argmax(numpy.abs(v_est[i,:])):
        v_est_max[i,j]=0
  data = numpy.transpose(numpy.nonzero(v_est_max))
  return data

def transfer_var_cluster(data):
  grouped_ids = {}
  for entry in data:
    id_value, class_label = entry
    if class_label not in grouped_ids:
      grouped_ids[class_label] = []
    grouped_ids[class_label].append(id_value)

  return grouped_ids

def assign_var_cluster(v_est, overlapping = False):
  if (overlapping):
    assign_method = assign_var_cluster_overlapping
  else:
    assign_method = assign_var_cluster_nonoverlapping

  var_class = [transfer_var_cluster(assign_method(v_est[d])) for d in range(len(v_est))]
  return var_class

"""# BIC Tuning"""

def all_zero_np(mat):
    return numpy.any(numpy.all(mat == 0, axis=0))

def BIC_vars(X,y,u_hat,v_hat,w_hat,beta_hat,mu_hat,rho = 0.5, y_dist = "Gaussian", overlapping = False):
  if overlapping:
    nvar_sel = [sum([sum(v_hat[k][i,:]!=0) for i in range(v_hat[k].shape[0])]) for k in range(len(v_hat))]
  else:
    nvar_sel = [sum([sum(v_hat[k][i,:]!=0)>0 for i in range(v_hat[k].shape[0])]) for k in range(len(v_hat))]


  if(any([all_zero_np(v_hat_1) for v_hat_1 in v_hat])):
    BIC_value = numpy.Inf
  else:
    BIC_value = 2*obj_func(X,y,u_hat,v_hat,w_hat,beta_hat,mu_hat,rho = rho, y_dist = y_dist)* u_hat.shape[0] + sum(nvar_sel) * math.log(u_hat.shape[0])
    BIC_value = BIC_value.detach().numpy()
  return BIC_value

def BIC_model(X,y,res, rho = 0.5, y_dist = "Gaussian", overlapping = False):
  return BIC_vars(X,y,res['u'],res['v'],res['w'],res['beta'],res['mu'],rho = rho, y_dist = y_dist, overlapping = overlapping)

def non_empty_bicluster(w_est, v_est):
  w_ass = assign_sample_cluster(w_est.detach().numpy())
  v_hat = [v_est_1.detach().numpy() for v_est_1 in v_est]
  v_ass = assign_var_cluster(v_hat)
  sample_clusters = list(w_ass.keys())
  var_clusters = list(set().union(*[list(v_ass_1.keys()) for v_ass_1 in v_ass]))
  all_clusters = set().union(sample_clusters,var_clusters)
  return(len(all_clusters))

def BIC_vars_ll(X,y,u_hat,v_hat,w_hat,beta_hat,mu_hat,rho = 0.5, y_dist = "Gaussian", overlapping = False):
  if overlapping:
    nvar_sel = [sum([sum(v_hat[k][i,:]!=0) for i in range(v_hat[k].shape[0])]) for k in range(len(v_hat))]
  else:
    nvar_sel = [sum([sum(v_hat[k][i,:]!=0)>0 for i in range(v_hat[k].shape[0])]) for k in range(len(v_hat))]

  if(any([all_zero_np(v_hat_1) for v_hat_1 in v_hat])):
    BIC_value = numpy.Inf
  else:
    BIC_value = 2*ll_func(X,y,u_hat,v_hat,w_hat,beta_hat,mu_hat,rho = rho, y_dist = y_dist) + sum(nvar_sel) * math.log(u_hat.shape[0])
    BIC_value = BIC_value.detach().numpy()
  return BIC_value

def BIC_model_ll(X,y,res, rho = 0.5, y_dist = "Gaussian", overlapping = False):
  return BIC_vars_ll(X,y,res['u'],res['v'],res['w'],res['beta'],res['mu'],rho = rho, y_dist = y_dist, overlapping = overlapping)

def eBIC_vars_ll(X,y,u_hat,v_hat,w_hat,beta_hat,mu_hat,rho = 0.5, y_dist = "Gaussian", overlapping = False):
  if overlapping:
    nvar_sel = [sum([sum(v_hat[k][i,:]!=0) for i in range(v_hat[k].shape[0])]) for k in range(len(v_hat))]
  else:
    nvar_sel = [sum([sum(v_hat[k][i,:]!=0)>0 for i in range(v_hat[k].shape[0])]) for k in range(len(v_hat))]

  tau_j = [math.log(special.comb(N = v_hat[k].shape[0], k = nvar_sel[k])) for k in range(len(v_hat))]

  if(any([all_zero_np(v_hat_1) for v_hat_1 in v_hat])):
    BIC_value = numpy.Inf
  else:
    BIC_value = 2*ll_func(X,y,u_hat,v_hat,w_hat,beta_hat,mu_hat,rho = rho, y_dist = y_dist) + sum(nvar_sel) * math.log(u_hat.shape[0]) + sum(tau_j)
    BIC_value = BIC_value.detach().numpy()
  return BIC_value

def eBIC_model_ll(X,y,res, rho = 0.5, y_dist = "Gaussian", overlapping = False):
  return eBIC_vars_ll(X,y,res['u'],res['v'],res['w'],res['beta'],res['mu'],rho = rho, y_dist = y_dist, overlapping = overlapping)

def eBIC_vars(X,y,u_hat,v_hat,w_hat,beta_hat,mu_hat,rho = 0.5, y_dist = "Gaussian", overlapping = False):
  if overlapping:
    nvar_sel = [sum([sum(v_hat[k][i,:]!=0) for i in range(v_hat[k].shape[0])]) for k in range(len(v_hat))]
  else:
    nvar_sel = [sum([sum(v_hat[k][i,:]!=0)>0 for i in range(v_hat[k].shape[0])]) for k in range(len(v_hat))]

  tau_j = [math.log(special.comb(N = v_hat[k].shape[0], k = nvar_sel[k])) for k in range(len(v_hat))]

  if(any([all_zero(v_hat_1) for v_hat_1 in v_hat])):
    BIC_value = numpy.Inf
  else:
    BIC_value = 2*obj_func(X,y,u_hat,v_hat,w_hat,beta_hat,mu_hat,rho = rho, y_dist = y_dist)* u_hat.shape[0] + sum(nvar_sel) * math.log(u_hat.shape[0]) + 2*sum(tau_j)
    BIC_value = BIC_value.detach().numpy()
  return BIC_value

def eBIC_model(X,y,res, rho = 0.5, y_dist = "Gaussian", overlapping = False):
  return eBIC_vars(X,y,res['u'],res['v'],res['w'],res['beta'],res['mu'],rho = rho, y_dist = y_dist, overlapping = overlapping)

def eBIC_vars_ll_v2(X,y,u_hat,v_hat,w_hat,beta_hat,mu_hat,rho = 0.5, y_dist = "Gaussian", overlapping = False):
  if overlapping:
    nvar_sel = [[sum([v_hat[k][i,j]!=0 for i in range(v_hat[k].shape[0])]) for j in range(v_hat[k].shape[1])] for k in range(len(v_hat))]
  else:
    nvar_sel = [[sum([v_hat[k][i,j]!=0 and j == numpy.argmax(numpy.abs(v_hat[k].detach().numpy()[i,:])) for i in range(v_hat[k].shape[0])]) for j in range(v_hat[k].shape[1])] for k in range(len(v_hat))]

  tau_j = [sum([math.log(special.comb(N = v_hat[k].shape[0], k = nvar_sel[k][i])) for i in range(v_hat[k].shape[1])]) for k in range(len(v_hat))]
  print(tau_j)
  nvar_sel_view = [sum(nvar_sel[k]) for k in range(len(v_hat))]
  if(any([all_zero(v_hat_1) for v_hat_1 in v_hat])):
    BIC_value = numpy.Inf
  else:
    BIC_value = 2*ll_func(X,y,u_hat,v_hat,w_hat,beta_hat,mu_hat,rho = rho, y_dist = y_dist) + sum(nvar_sel_view) * math.log(u_hat.shape[0]) + 2*sum(tau_j)
    BIC_value = BIC_value.detach().numpy()
  return BIC_value

def eBIC_model_ll_v2(X,y,res, rho = 0.5, y_dist = "Gaussian", overlapping = False):
  return eBIC_vars_ll_v2(X,y,res['u'],res['v'],res['w'],res['beta'],res['mu'],rho = rho, y_dist = y_dist, overlapping = overlapping)

def eBIC_vars_v2(X,y,u_hat,v_hat,w_hat,beta_hat,mu_hat,rho = 0.5, y_dist = "Gaussian", overlapping = False):
  if overlapping:
    nvar_sel = [[sum([v_hat[k][i,j]!=0 for i in range(v_hat[k].shape[0])]) for j in range(v_hat[k].shape[1])] for k in range(len(v_hat))]
  else:
    nvar_sel = [[sum([v_hat[k][i,j]!=0 and j == numpy.argmax(numpy.abs(v_hat[k].detach().numpy()[i,:])) for i in range(v_hat[k].shape[0])]) for j in range(v_hat[k].shape[1])] for k in range(len(v_hat))]

  tau_j = [sum([math.log(special.comb(N = v_hat[k].shape[0], k = nvar_sel[k][i])) for i in range(v_hat[k].shape[1])]) for k in range(len(v_hat))]
  print(tau_j)
  nvar_sel_view = [sum(nvar_sel[k]) for k in range(len(v_hat))]
  if(any([all_zero(v_hat_1) for v_hat_1 in v_hat])):
    BIC_value = numpy.Inf
  else:
    BIC_value = 2*obj_func(X,y,u_hat,v_hat,w_hat,beta_hat,mu_hat,rho = rho, y_dist = y_dist)* u_hat.shape[0] + sum(nvar_sel_view) * math.log(u_hat.shape[0]) + 2*sum(tau_j)
    BIC_value = BIC_value.detach().numpy()
  return BIC_value

def eBIC_model_v2(X,y,res, rho = 0.5, y_dist = "Gaussian", overlapping = False):
  return eBIC_vars_v2(X,y,res['u'],res['v'],res['w'],res['beta'],res['mu'],rho = rho, y_dist = y_dist, overlapping = overlapping)

def eBIC_vars_v3(X,y,u_hat,v_hat,w_hat,beta_hat,mu_hat,rho = 0.5, y_dist = "Gaussian", overlapping = False):
  if overlapping:
    nvar_sel = [[sum([v_hat[k][i,j]!=0 for i in range(v_hat[k].shape[0])]) for j in range(v_hat[k].shape[1])] for k in range(len(v_hat))]
  else:
    nvar_sel = [[sum([v_hat[k][i,j]!=0 and j == numpy.argmax(numpy.abs(v_hat[k].detach().numpy()[i,:])) for i in range(v_hat[k].shape[0])]) for j in range(v_hat[k].shape[1])] for k in range(len(v_hat))]

  tau_j = [sum([math.log(special.comb(N = v_hat[k].shape[0], k = nvar_sel[k][i])) for i in range(v_hat[k].shape[1])]) for k in range(len(v_hat))]
  logp = [math.log(v_hat[k].shape[0]) for k in range(len(v_hat))]
  #print(tau_j)
  #print(logp)
  nvar_sel_view = [sum(nvar_sel[k]) for k in range(len(v_hat))]
  if(any([all_zero(v_hat_1) for v_hat_1 in v_hat])):
    BIC_value = numpy.Inf
  else:
    BIC_value = 2*obj_func(X,y,u_hat,v_hat,w_hat,beta_hat,mu_hat,rho = rho, y_dist = y_dist)* u_hat.shape[0] + sum(nvar_sel_view) * math.log(u_hat.shape[0]) + 2*sum([nvar_sel_view[k] * math.log(v_hat[k].shape[0]) for k in range(len(v_hat))])
    BIC_value = BIC_value.detach().numpy()
  return BIC_value

def eBIC_model_v3(X,y,res, rho = 0.5, y_dist = "Gaussian", overlapping = False):
  return eBIC_vars_v3(X,y,res['u'],res['v'],res['w'],res['beta'],res['mu'],rho = rho, y_dist = y_dist, overlapping = overlapping)

def eBIC_tuning_v3_choose_k_solve_v0(X, y, ncom = None, parallel = False, rho = 0.5, y_dist = "Gaussian", overlapping = False, seed_solve = 1729, ncom_range=[2,10], search_time = 60, lambda_v = [0,1], nint = 10, maxit_large = 50000, tol = 1E-5, step = 1E-2, seed_sel=1):
  nview = len(X)

  if ncom is not None:
    ncom_list = [ncom]
  else:
    ncom_list = range(ncom_range[0],ncom_range[1]+1)

  lambda_list = numpy.linspace(lambda_v[0], lambda_v[1], nint+1)
  max_num = len(ncom_list) * len(lambda_list)



  def BIC_par(ncom, comb_1):
    print(ncom_1, comb_1)
    res = solve_bicluster_v0(X, y,rho = rho, ncom=ncom, lambda_v = list(comb_1), maxit_large = maxit_large, tol = tol, step = step, y_dist = y_dist, seed = seed_solve)
    BIC_vals = eBIC_model_v3(X,y,res,rho = rho, y_dist = y_dist, overlapping = overlapping)
    print(BIC_vals)
    return BIC_vals

  for ncom_1 in ncom_list:
    random.seed(seed_sel+ncom_1)
    comb = random.sample(sorted(set(itertools.product(lambda_list, repeat = nview))), search_time)

    if parallel:
      print("start")
      BIC_vals = Parallel(n_jobs=-2)(delayed(BIC_par)(ncom = ncom_1, comb_1 = comb_1) for comb_1 in comb)
      #print(comb)
      #print(BIC_vals)
      best_comb = comb[numpy.argmin(BIC_vals)]
    else:
      min_BIC = numpy.Inf
      for comb_1 in comb:
        print(comb_1)
        res = solve_bicluster_v0(X, y,rho = rho, ncom=comb_1[0], lambda_v = list(comb_1[1]), maxit_large = maxit_large, tol = tol, step = step, y_dist = y_dist, seed = seed_solve)
        BIC_val = eBIC_model_v3(X,y,res,rho = rho, y_dist = y_dist, overlapping = overlapping)
        print(BIC_val)
        if BIC_val < min_BIC:
          best_comb = comb_1
          best_res = res
      #BIC_vals = [BIC_model(solve_bicluster(X, y, ncom=comb_1[0], lambda_v = list(comb_1[1]), maxit_large = maxit_large, tol = tol, step = step)) for comb_1 in comb]
    #best_comb = comb[numpy.argmin(BIC_vals)]

    best_res_ncom = solve_bicluster_v0(X, y,rho = rho, ncom=ncom_1, lambda_v = list(best_comb), maxit_large = maxit_large, tol = tol, step = step, y_dist = y_dist)
    k_rec = non_empty_bicluster(best_res_ncom['w'], best_res_ncom['v'])
    print(k_rec)

    # if the number of non empty bicluster is smaller than ncom_1, then we break
    if(k_rec < ncom_1):
      print("Number of Bicluster Found")
      if(ncom_1==2):
        best_comb_full = [ncom_1, best_comb]
      break
    # Otherwise, we will update the best combination
    #print(ncom_1)
    best_comb_full = [ncom_1, best_comb]

  return(best_comb_full)

def BIC_tuning_choose_k_solve_v0(X, y, ncom = None, parallel = False, rho = 0.5, y_dist = "Gaussian", overlapping = False, seed_solve = 1729, ncom_range=[2,10], search_time = 60, lambda_v = [0,1], nint = 10, maxit_large = 50000, tol = 1E-5, step = 1E-2, seed_sel=1):
  nview = len(X)

  if ncom is not None:
    ncom_list = [ncom]
  else:
    ncom_list = range(ncom_range[0],ncom_range[1]+1)

  lambda_list = numpy.linspace(lambda_v[0], lambda_v[1], nint+1)
  max_num = len(ncom_list) * len(lambda_list)



  def BIC_par(ncom, comb_1):
    print(ncom_1, comb_1)
    res = solve_bicluster_v0(X, y,rho = rho, ncom=ncom, lambda_v = list(comb_1), maxit_large = maxit_large, tol = tol, step = step, y_dist = y_dist, seed = seed_solve)
    BIC_vals = BIC_model(X,y,res,rho = rho, y_dist = y_dist, overlapping = overlapping)
    print(BIC_vals)
    return BIC_vals

  for ncom_1 in ncom_list:
    random.seed(seed_sel)
    comb = random.sample(sorted(set(itertools.product(lambda_list, repeat = nview))), search_time)

    if parallel:
      print("start")
      BIC_vals = Parallel(n_jobs=-2)(delayed(BIC_par)(ncom = ncom_1, comb_1 = comb_1) for comb_1 in comb)
      #print(comb)
      #print(BIC_vals)
      best_comb = comb[numpy.argmin(BIC_vals)]
    else:
      min_BIC = numpy.Inf
      for comb_1 in comb:
        print(comb_1)
        res = solve_bicluster_v0(X, y,rho = rho, ncom=comb_1[0], lambda_v = list(comb_1[1]), maxit_large = maxit_large, tol = tol, step = step, y_dist = y_dist, seed = seed_solve)
        BIC_val = BIC_model(X,y,res,rho = rho, y_dist = y_dist, overlapping = overlapping)
        print(BIC_val)
        if BIC_val < min_BIC:
          best_comb = comb_1
          best_res = res
      #BIC_vals = [BIC_model(solve_bicluster(X, y, ncom=comb_1[0], lambda_v = list(comb_1[1]), maxit_large = maxit_large, tol = tol, step = step)) for comb_1 in comb]
    #best_comb = comb[numpy.argmin(BIC_vals)]

    best_res_ncom = solve_bicluster_v0(X, y,rho = rho, ncom=ncom_1, lambda_v = list(best_comb), maxit_large = maxit_large, tol = tol, step = step, y_dist = y_dist)
    k_rec = non_empty_bicluster(best_res_ncom['w'], best_res_ncom['v'])
    print(k_rec)

    # if the number of non empty bicluster is smaller than ncom_1, then we break
    if(k_rec < ncom_1):
      print("Number of Bicluster Found")
      if(ncom_1==2):
        best_comb_full = [ncom_1, best_comb]
      break
    # Otherwise, we will update the best combination
    #print(ncom_1)
    best_comb_full = [ncom_1, best_comb]

  return(best_comb_full)

def BIC_tuning_ll_choose_k_solve_v0(X, y, ncom = None, parallel = False, rho = 0.5, y_dist = "Gaussian", overlapping = False, seed_solve = 1729, ncom_range=[2,10], search_time = 60, lambda_v = [0,1], nint = 10, maxit_large = 50000, tol = 1E-5, step = 1E-2, seed_sel=1):
  nview = len(X)

  if ncom is not None:
    ncom_list = [ncom]
  else:
    ncom_list = range(ncom_range[0],ncom_range[1]+1)

  lambda_list = numpy.linspace(lambda_v[0], lambda_v[1], nint+1)
  max_num = len(ncom_list) * len(lambda_list)



  def BIC_par(ncom, comb_1):
    print(ncom_1, comb_1)
    res = solve_bicluster_v0(X, y,rho = rho, ncom=ncom, lambda_v = list(comb_1), maxit_large = maxit_large, tol = tol, step = step, y_dist = y_dist, seed = seed_solve)
    BIC_vals = BIC_model_ll(X,y,res,rho = rho, y_dist = y_dist, overlapping = overlapping)
    print(BIC_vals)
    return BIC_vals

  for ncom_1 in ncom_list:
    random.seed(seed_sel)
    comb = random.sample(sorted(set(itertools.product(lambda_list, repeat = nview))), search_time)

    if parallel:
      print("start")
      BIC_vals = Parallel(n_jobs=-2)(delayed(BIC_par)(ncom = ncom_1, comb_1 = comb_1) for comb_1 in comb)
      #print(comb)
      #print(BIC_vals)
      best_comb = comb[numpy.argmin(BIC_vals)]
    else:
      min_BIC = numpy.Inf
      for comb_1 in comb:
        print(comb_1)
        res = solve_bicluster_v0(X, y,rho = rho, ncom=comb_1[0], lambda_v = list(comb_1[1]), maxit_large = maxit_large, tol = tol, step = step, y_dist = y_dist, seed = seed_solve)
        BIC_val = BIC_model_ll(X,y,res,rho = rho, y_dist = y_dist, overlapping = overlapping)
        print(BIC_val)
        if BIC_val < min_BIC:
          best_comb = comb_1
          best_res = res
      #BIC_vals = [BIC_model(solve_bicluster(X, y, ncom=comb_1[0], lambda_v = list(comb_1[1]), maxit_large = maxit_large, tol = tol, step = step)) for comb_1 in comb]
    #best_comb = comb[numpy.argmin(BIC_vals)]

    best_res_ncom = solve_bicluster_v0(X, y,rho = rho, ncom=ncom_1, lambda_v = list(best_comb), maxit_large = maxit_large, tol = tol, step = step, y_dist = y_dist)
    k_rec = non_empty_bicluster(best_res_ncom['w'], best_res_ncom['v'])
    print(k_rec)

    # if the number of non empty bicluster is smaller than ncom_1, then we break
    if(k_rec < ncom_1):
      print("Number of Bicluster Found")
      if(ncom_1==2):
        best_comb_full = [ncom_1, best_comb]
      break
    # Otherwise, we will update the best combination
    #print(ncom_1)
    best_comb_full = [ncom_1, best_comb]

  return(best_comb_full)

def eBIC_vars_ll_v3(X,y,u_hat,v_hat,w_hat,beta_hat,mu_hat,rho = 0.5, y_dist = "Gaussian", overlapping = False):
  if overlapping:
    nvar_sel = [[sum([v_hat[k][i,j]!=0 for i in range(v_hat[k].shape[0])]) for j in range(v_hat[k].shape[1])] for k in range(len(v_hat))]
  else:
    nvar_sel = [[sum([v_hat[k][i,j]!=0 and j == numpy.argmax(numpy.abs(v_hat[k].detach().numpy()[i,:])) for i in range(v_hat[k].shape[0])]) for j in range(v_hat[k].shape[1])] for k in range(len(v_hat))]

  # tau_j = [sum([math.log(special.comb(N = v_hat[k].shape[0], k = nvar_sel[k][i])) for i in range(v_hat[k].shape[1])]) for k in range(len(v_hat))]
  logp = [math.log(v_hat[k].shape[0]) for k in range(len(v_hat))]
  #print(tau_j)
  #print(logp)
  nvar_sel_view = [sum(nvar_sel[k]) for k in range(len(v_hat))]
  if(any([all_zero(v_hat_1) for v_hat_1 in v_hat])):
    BIC_value = numpy.Inf
  else:
    BIC_value = 2*ll_func(X,y,u_hat,v_hat,w_hat,beta_hat,mu_hat,rho = rho, y_dist = y_dist) + sum(nvar_sel_view) * math.log(u_hat.shape[0]) + 2*sum([nvar_sel_view[k] * math.log(v_hat[k].shape[0]) for k in range(len(v_hat))])
    BIC_value = BIC_value.detach().numpy()
  return BIC_value

def eBIC_model_ll_v3(X,y,res, rho = 0.5, y_dist = "Gaussian", overlapping = False):
  return eBIC_vars_ll_v3(X,y,res['u'],res['v'],res['w'],res['beta'],res['mu'],rho = rho, y_dist = y_dist, overlapping = overlapping)

def eBIC_tuning_v3_ll_choose_k_solve_v0_diff_lambda(X, y, ncom = None, parallel = False, rho = 0.5, y_dist = "Gaussian", overlapping = False, seed_solve = 1729, ncom_range=[2,10], search_time = 60, lambda_min = None, lambda_max = None, nint = 10, maxit_large = 50000, tol = 1E-5, step = 1E-2, seed_sel=1):
  nview = len(X)

  if ncom is not None:
    ncom_list = [ncom]
  else:
    ncom_list = range(ncom_range[0],ncom_range[1]+1)

  # lambda_list = numpy.linspace(lambda_v[0], lambda_v[1], nint+1)
  # max_num = len(ncom_list) * len(lambda_list)
  if lambda_min is None:
    lambda_min = [[0]*ncom_range[1]]*nview

  if lambda_max is None:
    lambda_max = [[1]*ncom_range[1]]*nview

  lambda_list = [[numpy.linspace(lambda_min_ind_0, lambda_max_ind_0, nint+1) for lambda_min_ind_0, lambda_max_ind_0 in zip(lambda_min_0, lambda_max_0)] for lambda_min_0,lambda_max_0 in zip(lambda_min, lambda_max)]
  max_num = len(ncom_list) * len(lambda_list)

  num_samples = min(search_time, max_num)

  def BIC_par(ncom, comb_1):
    print(ncom, comb_1)
    #print(comb_1[0][0]*step)
    res = solve_bicluster_v0_change_lambda(X, y,rho = rho, ncom=ncom, lambda_v = list(comb_1), maxit_large = maxit_large, tol = tol, step = step, y_dist = y_dist, seed = seed_solve)
    BIC_vals = eBIC_model_ll_v3(X,y,res,rho = rho, y_dist = y_dist, overlapping = overlapping)
    print(BIC_vals)
    return BIC_vals

  for ncom_1 in ncom_list:
    random.seed(seed_sel)
    #comb = random.sample(sorted(set(itertools.product(lambda_list, repeat = nview))), search_time)
    comb = set()

    # Sample unique combinations until reaching the desired sample size
    while len(comb) < num_samples:
      # For each sample, choose one random element from each sublist in list_of_lists
      combination = tuple(tuple(random.choice(array) for array in sublist) for sublist in lambda_list)

      # Add the combination to the set (duplicates will be ignored)
      comb.add(combination)

    comb = list(comb)

    if parallel:
      print("start")
      BIC_vals = Parallel(n_jobs=-2)(delayed(BIC_par)(ncom = ncom_1, comb_1 = list(comb_1)) for comb_1 in comb)
      #print(comb)
      #print(BIC_vals)
      best_comb = comb[numpy.argmin(BIC_vals)]
    else:
      min_BIC = numpy.Inf
      for comb_1 in comb:
        print(comb_1)
        res = solve_bicluster_v0_change_lambda(X, y,rho = rho, ncom=comb_1[0], lambda_v = list(comb_1[1]), maxit_large = maxit_large, tol = tol, step = step, y_dist = y_dist, seed = seed_solve)
        BIC_val = eBIC_model_ll_v3(X,y,res,rho = rho, y_dist = y_dist, overlapping = overlapping)
        print(BIC_val)
        if BIC_val < min_BIC:
          best_comb = comb_1
          best_res = res
      #BIC_vals = [BIC_model(solve_bicluster(X, y, ncom=comb_1[0], lambda_v = list(comb_1[1]), maxit_large = maxit_large, tol = tol, step = step)) for comb_1 in comb]
    #best_comb = comb[numpy.argmin(BIC_vals)]

    best_res_ncom = solve_bicluster_v0_change_lambda(X, y,rho = rho, ncom=ncom_1, lambda_v = list(best_comb), maxit_large = maxit_large, tol = tol, step = step, y_dist = y_dist)
    k_rec = non_empty_bicluster(best_res_ncom['w'], best_res_ncom['v'])
    print(k_rec)

    # if the number of non empty bicluster is smaller than ncom_1, then we break
    if(k_rec < ncom_1):
      print("Number of Bicluster Found")
      if(ncom_1==2):
        best_comb_full = [ncom_1, best_comb]
      break
    # Otherwise, we will update the best combination
    #print(ncom_1)
    best_comb_full = [ncom_1, best_comb]

  return(best_comb_full)

def eBIC_tuning_v3_choose_k_solve_v0_diff_lambda(X, y, ncom = None, parallel = False, rho = 0.5, y_dist = "Gaussian", overlapping = False, seed_solve = 1729, ncom_range=[2,10], search_time = 60, lambda_min = None, lambda_max = None, nint = 10, maxit_large = 50000, tol = 1E-5, step = 1E-2, seed_sel=1):
  nview = len(X)

  if ncom is not None:
    ncom_list = [ncom]
  else:
    ncom_list = range(ncom_range[0],ncom_range[1]+1)

  # lambda_list = numpy.linspace(lambda_v[0], lambda_v[1], nint+1)
  # max_num = len(ncom_list) * len(lambda_list)

  if lambda_min is None:
    lambda_min = [[0]*ncom_range[1]]*nview

  if lambda_max is None:
    lambda_max = [[1]*ncom_range[1]]*nview

  lambda_list = [[numpy.linspace(lambda_min_ind_0, lambda_max_ind_0, nint+1) for lambda_min_ind_0, lambda_max_ind_0 in zip(lambda_min_0, lambda_max_0)] for lambda_min_0,lambda_max_0 in zip(lambda_min, lambda_max)]
  max_num = len(ncom_list) * len(lambda_list)

  num_samples = min(search_time, max_num)

  def BIC_par(ncom, comb_1):
    print(ncom_1, comb_1)
    res = solve_bicluster_v0_change_lambda(X, y,rho = rho, ncom=ncom, lambda_v = list(comb_1), maxit_large = maxit_large, tol = tol, step = step, y_dist = y_dist, seed = seed_solve)
    BIC_vals = eBIC_model_v3(X,y,res,rho = rho, y_dist = y_dist, overlapping = overlapping)
    print(BIC_vals)
    return BIC_vals

  for ncom_1 in ncom_list:
    random.seed(seed_sel)
    # comb = random.sample(sorted(set(itertools.product(lambda_list, repeat = nview))), search_time)
    comb = set()

    # Sample unique combinations until reaching the desired sample size
    while len(comb) < num_samples:
      # For each sample, choose one random element from each sublist in list_of_lists
      combination = tuple(tuple(random.choice(array) for array in sublist) for sublist in lambda_list)

      # Add the combination to the set (duplicates will be ignored)
      comb.add(combination)

    comb = list(comb)

    if parallel:
      print("start")
      BIC_vals = Parallel(n_jobs=-2)(delayed(BIC_par)(ncom = ncom_1, comb_1 = comb_1) for comb_1 in comb)
      #print(comb)
      #print(BIC_vals)
      best_comb = comb[numpy.argmin(BIC_vals)]
    else:
      min_BIC = numpy.Inf
      for comb_1 in comb:
        print(comb_1)
        res = solve_bicluster_v0_change_lambda(X, y,rho = rho, ncom=comb_1[0], lambda_v = list(comb_1[1]), maxit_large = maxit_large, tol = tol, step = step, y_dist = y_dist, seed = seed_solve)
        BIC_val = eBIC_model_v3(X,y,res,rho = rho, y_dist = y_dist, overlapping = overlapping)
        print(BIC_val)
        if BIC_val < min_BIC:
          best_comb = comb_1
          best_res = res
      #BIC_vals = [BIC_model(solve_bicluster(X, y, ncom=comb_1[0], lambda_v = list(comb_1[1]), maxit_large = maxit_large, tol = tol, step = step)) for comb_1 in comb]
    #best_comb = comb[numpy.argmin(BIC_vals)]

    best_res_ncom = solve_bicluster_v0_change_lambda(X, y,rho = rho, ncom=ncom_1, lambda_v = list(best_comb), maxit_large = maxit_large, tol = tol, step = step, y_dist = y_dist)
    k_rec = non_empty_bicluster(best_res_ncom['w'], best_res_ncom['v'])
    print(k_rec)

    # if the number of non empty bicluster is smaller than ncom_1, then we break
    if(k_rec < ncom_1):
      print("Number of Bicluster Found")
      if(ncom_1==2):
        best_comb_full = [ncom_1, best_comb]
      break
    # Otherwise, we will update the best combination
    #print(ncom_1)
    best_comb_full = [ncom_1, best_comb]

  return(best_comb_full)

def BIC_tuning_diff_lambda(X, y, ncom = None, parallel = False, rho = 0.5, y_dist = "Gaussian", overlapping = False, seed_solve = 1729, ncom_range=[2,10], search_time = 60, lambda_min = None, lambda_max = None, nint = 10, maxit_large = 50000, tol = 1E-5, step = 1E-2, seed_sel=1):
  nview = len(X)

  if ncom is not None:
    ncom_list = [ncom]
  else:
    ncom_list = range(ncom_range[0],ncom_range[1]+1)

  # lambda_list = numpy.linspace(lambda_v[0], lambda_v[1], nint+1)
  # max_num = len(ncom_list) * len(lambda_list)
  if lambda_min is None:
    lambda_min = [[0]*ncom_range[1]]*nview

  if lambda_max is None:
    lambda_max = [[1]*ncom_range[1]]*nview

  lambda_list = [[numpy.linspace(lambda_min_ind_0, lambda_max_ind_0, nint+1) for lambda_min_ind_0, lambda_max_ind_0 in zip(lambda_min_0, lambda_max_0)] for lambda_min_0,lambda_max_0 in zip(lambda_min, lambda_max)]
  max_num = len(ncom_list) * len(lambda_list)

  num_samples = min(search_time, max_num)

  def BIC_par(ncom, comb_1):
    print(ncom, comb_1)
    #print(comb_1[0][0]*step)
    res = solve_bicluster_v0_change_lambda(X, y,rho = rho, ncom=ncom, lambda_v = list(comb_1), maxit_large = maxit_large, tol = tol, step = step, y_dist = y_dist, seed = seed_solve)
    BIC_vals = BIC_model(X,y,res,rho = rho, y_dist = y_dist, overlapping = overlapping)
    print(BIC_vals)
    return BIC_vals

  for ncom_1 in ncom_list:
    random.seed(seed_sel)
    #comb = random.sample(sorted(set(itertools.product(lambda_list, repeat = nview))), search_time)
    comb = set()

    # Sample unique combinations until reaching the desired sample size
    while len(comb) < num_samples:
      # For each sample, choose one random element from each sublist in list_of_lists
      combination = tuple(tuple(random.choice(array) for array in sublist) for sublist in lambda_list)

      # Add the combination to the set (duplicates will be ignored)
      comb.add(combination)

    comb = list(comb)

    if parallel:
      print("start")
      BIC_vals = Parallel(n_jobs=-2)(delayed(BIC_par)(ncom = ncom_1, comb_1 = list(comb_1)) for comb_1 in comb)
      #print(comb)
      #print(BIC_vals)
      best_comb = comb[numpy.argmin(BIC_vals)]
    else:
      min_BIC = numpy.Inf
      for comb_1 in comb:
        print(comb_1)
        res = solve_bicluster_v0_change_lambda(X, y,rho = rho, ncom=comb_1[0], lambda_v = list(comb_1[1]), maxit_large = maxit_large, tol = tol, step = step, y_dist = y_dist, seed = seed_solve)
        BIC_val = BIC_model(X,y,res,rho = rho, y_dist = y_dist, overlapping = overlapping)
        print(BIC_val)
        if BIC_val < min_BIC:
          best_comb = comb_1
          best_res = res
      #BIC_vals = [BIC_model(solve_bicluster(X, y, ncom=comb_1[0], lambda_v = list(comb_1[1]), maxit_large = maxit_large, tol = tol, step = step)) for comb_1 in comb]
    #best_comb = comb[numpy.argmin(BIC_vals)]

    best_res_ncom = solve_bicluster_v0_change_lambda(X, y,rho = rho, ncom=ncom_1, lambda_v = list(best_comb), maxit_large = maxit_large, tol = tol, step = step, y_dist = y_dist)
    k_rec = non_empty_bicluster(best_res_ncom['w'], best_res_ncom['v'])
    print(k_rec)

    # if the number of non empty bicluster is smaller than ncom_1, then we break
    if(k_rec < ncom_1):
      print("Number of Bicluster Found")
      if(ncom_1==2):
        best_comb_full = [ncom_1, best_comb]
      break
    # Otherwise, we will update the best combination
    #print(ncom_1)
    best_comb_full = [ncom_1, best_comb]

  return(best_comb_full)

def eBIC_vars_v3_add_cov(X,y,u_hat,v_hat,w_hat,beta_hat,mu_hat,X_e = None, rho = 0.5, y_dist = "Gaussian", overlapping = False):
  if overlapping:
    nvar_sel = [[sum([v_hat[k][i,j]!=0 for i in range(v_hat[k].shape[0])]) for j in range(v_hat[k].shape[1])] for k in range(len(v_hat))]
  else:
    nvar_sel = [[sum([v_hat[k][i,j]!=0 and j == numpy.argmax(numpy.abs(v_hat[k].detach().numpy()[i,:])) for i in range(v_hat[k].shape[0])]) for j in range(v_hat[k].shape[1])] for k in range(len(v_hat))]

  tau_j = [sum([math.log(special.comb(N = v_hat[k].shape[0], k = nvar_sel[k][i])) for i in range(v_hat[k].shape[1])]) for k in range(len(v_hat))]
  logp = [math.log(v_hat[k].shape[0]) for k in range(len(v_hat))]
  #print(tau_j)
  #print(logp)
  nvar_sel_view = [sum(nvar_sel[k]) for k in range(len(v_hat))]
  if(any([all_zero(v_hat_1) for v_hat_1 in v_hat])):
    BIC_value = numpy.Inf
  else:
    BIC_value = 2*obj_func_v3(X,y,u_hat,v_hat,w_hat,beta_hat,mu_hat,X_e=X_e,rho = rho, y_dist = y_dist)* u_hat.shape[0] + sum(nvar_sel_view) * math.log(u_hat.shape[0]) + 2*sum([nvar_sel_view[k] * math.log(v_hat[k].shape[0]) for k in range(len(v_hat))])
    BIC_value = BIC_value.detach().numpy()
  return BIC_value

def eBIC_model_v3_add_cov(X,y,res, X_e = None, rho = 0.5, y_dist = "Gaussian", overlapping = False):
  return eBIC_vars_v3_add_cov(X,y,res['u'],res['v'],res['w'],res['beta'],res['mu'],X_e = X_e, rho = rho, y_dist = y_dist, overlapping = overlapping)

def eBIC_tuning_v3_choose_k_solve_v0_add_cov_diff_lambda(X, y, X_e = None, ncom = None, parallel = False, rho = 0.5, y_dist = "Gaussian", overlapping = False, seed_solve = 1729, ncom_range=[2,10], search_time = 60, lambda_min = None, lambda_max = None, nint = 10, maxit_large = 50000, tol = 1E-5, step = 1E-2, seed_sel=1):
  nview = len(X)

  if ncom is not None:
    ncom_list = [ncom]
  else:
    ncom_list = range(ncom_range[0],ncom_range[1]+1)

  # lambda_list = numpy.linspace(lambda_v[0], lambda_v[1], nint+1)
  # max_num = len(ncom_list) * len(lambda_list)

  if lambda_min is None:
    lambda_min = [[0]*ncom_range[1]]*nview

  if lambda_max is None:
    lambda_max = [[1]*ncom_range[1]]*nview

  lambda_list = [[numpy.linspace(lambda_min_ind_0, lambda_max_ind_0, nint+1) for lambda_min_ind_0, lambda_max_ind_0 in zip(lambda_min_0, lambda_max_0)] for lambda_min_0,lambda_max_0 in zip(lambda_min, lambda_max)]
  max_num = len(ncom_list) * len(lambda_list)

  num_samples = min(search_time, max_num)

  def BIC_par(ncom, comb_1):
    print(ncom_1, comb_1)
    res = solve_bicluster_v0_change_lambda_add_cov(X, y,rho = rho, ncom=ncom, lambda_v = list(comb_1), X_e = X_e, maxit_large = maxit_large, tol = tol, step = step, y_dist = y_dist, seed = seed_solve)
    BIC_vals = eBIC_model_v3_add_cov(X,y,res,X_e = X_e,rho = rho, y_dist = y_dist, overlapping = overlapping)
    print(BIC_vals)
    return BIC_vals

  for ncom_1 in ncom_list:
    random.seed(seed_sel)
    # comb = random.sample(sorted(set(itertools.product(lambda_list, repeat = nview))), search_time)
    comb = set()

    # Sample unique combinations until reaching the desired sample size
    while len(comb) < num_samples:
      # For each sample, choose one random element from each sublist in list_of_lists
      combination = tuple(tuple(random.choice(array) for array in sublist) for sublist in lambda_list)

      # Add the combination to the set (duplicates will be ignored)
      comb.add(combination)

    comb = list(comb)

    if parallel:
      print("start")
      BIC_vals = Parallel(n_jobs=-2)(delayed(BIC_par)(ncom = ncom_1, comb_1 = comb_1) for comb_1 in comb)
      #print(comb)
      #print(BIC_vals)
      best_comb = comb[numpy.argmin(BIC_vals)]
    else:
      min_BIC = numpy.Inf
      for comb_1 in comb:
        print(comb_1)
        res = solve_bicluster_v0_change_lambda_add_cov(X, y,rho = rho, ncom=comb_1[0], lambda_v = list(comb_1[1]), X_e = X_e, maxit_large = maxit_large, tol = tol, step = step, y_dist = y_dist, seed = seed_solve)
        BIC_val = eBIC_model_v3_add_cov(X,y,res,X_e = X_e,rho = rho, y_dist = y_dist, overlapping = overlapping)
        print(BIC_val)
        if BIC_val < min_BIC:
          best_comb = comb_1
          best_res = res
      #BIC_vals = [BIC_model(solve_bicluster(X, y, ncom=comb_1[0], lambda_v = list(comb_1[1]), maxit_large = maxit_large, tol = tol, step = step)) for comb_1 in comb]
    #best_comb = comb[numpy.argmin(BIC_vals)]

    best_res_ncom = solve_bicluster_v0_change_lambda_add_cov(X, y,rho = rho, ncom=ncom_1, lambda_v = list(best_comb), X_e = X_e, maxit_large = maxit_large, tol = tol, step = step, y_dist = y_dist)
    k_rec = non_empty_bicluster(best_res_ncom['w'], best_res_ncom['v'])
    print(k_rec)

    # if the number of non empty bicluster is smaller than ncom_1, then we break
    if(k_rec < ncom_1):
      print("Number of Bicluster Found")
      if(ncom_1==2):
        best_comb_full = [ncom_1, best_comb]
      break
    # Otherwise, we will update the best combination
    #print(ncom_1)
    best_comb_full = [ncom_1, best_comb]

  return(best_comb_full)

"""# Performance Evaluation"""

def col_class_info_nonoverlapping(v_est):
  v_est_max = v_est.copy()
  for i in range(v_est.shape[0]):
    for j in range(v_est.shape[1]):
      if j != numpy.argmax(numpy.abs(v_est[i,:])):
        v_est_max[i,j]=0
      elif v_est[i,j] == 0:
        v_est_max[i,j]=0
      else:
        v_est_max[i,j]=1

  return v_est_max

def col_class_info_overlapping(v_est):
  v_est_max = v_est.copy()
  for i in range(v_est.shape[0]):
    for j in range(v_est.shape[1]):
      if v_est[i,j]!=0:
        v_est_max[i,j]=1
  return v_est_max

def tmp_mat_jaccard(w,v, overlapping = False):
  w_est = w.detach().numpy().copy()
  for i in range(w_est.shape[0]):
    for j in range(w_est.shape[1]):
      if j != numpy.argmax(numpy.abs(w_est[i,:])):
        w_est[i,j]=0
      else :
        w_est[i,j]=1

  if (overlapping):
    assign_method = col_class_info_overlapping
  else:
    assign_method = col_class_info_nonoverlapping

  v_est = [assign_method(v_1.detach().numpy()) for v_1 in v]

  return([w_est, v_est])

def performance_eval(w_est, v_est, w_true, v_true, overlapping = False):
    res1 = tmp_mat_jaccard(w_est, v_est, overlapping)
    res2 = tmp_mat_jaccard(w_true, v_true)

    D = len(v_est)
    k1 = w_est.shape[1]
    k2 = w_true.shape[1]

    jaccard_mats = []
    rel = []
    rev = []
    fscore = []
    fps = []
    fns = []
    fpmats = []
    fnmats = []

    for d in range(D):
        fpmat = numpy.zeros((k1,k2))
        fnmat = numpy.zeros((k1,k2))
        jaccard_mat = numpy.zeros((k1,k2))
        for i in range(k1):
            for j in range(k2):
                A1 = res1[0][:,i].reshape(-1,1)@res1[1][d][:,i].reshape(1,-1)
                A = numpy.where(A1.flatten()>0)[0]
                B1 = res2[0][:,j].reshape(-1,1)@res2[1][d][:,j].reshape(1,-1)
                B = numpy.where(B1.flatten()>0)[0]

                C = set(A).intersection(set(B))
                jaccard_mat[i,j] = len(C)/(len(A)+len(B)-len(C))

                fn_k = numpy.zeros((w_est.shape[0], v_est[d].shape[0]))
                fp_k = numpy.zeros((w_est.shape[0], v_est[d].shape[0]))
                for p in range(w_est.shape[0]):
                  for q in range(v_est[d].shape[0]):
                    if (A1[p,q]==1 and B1[p,q] == 0):
                      fp_k[p,q] = 1
                      fn_k[p,q] = 0
                    elif (A1[p,q]==0 and B1[p,q] == 1):
                      fp_k[p,q] = 0
                      fn_k[p,q] = 1
                fnmat[i,j] = numpy.mean(fn_k)
                fpmat[i,j] = numpy.mean(fp_k)

        fps.append(numpy.mean(numpy.min(fpmat,axis=1)))
        fns.append(numpy.mean(numpy.min(fnmat,axis=1)))
        jaccard_mats.append(jaccard_mat)
        fpmats.append(fpmat)
        fnmats.append(fnmat)
        reld = numpy.mean(numpy.max(jaccard_mat,axis=0))
        revd = numpy.mean(numpy.max(jaccard_mat,axis=1))
        rel.append(reld)
        rev.append(revd)
        fscore.append(2*reld*revd/(reld+revd))

    return {'rev': [numpy.mean(rev)], 'rel': [numpy.mean(rel)], 'fscore': [numpy.mean(fscore)], 'fp': [numpy.mean(fps)], 'fn': [numpy.mean(fns)]}
    #return {'rev': rev, 'rel': rel, 'fscore': fscore, 'fp': fps, 'fn': fns}
    #return numpy.mean(rev), numpy.mean(rel), numpy.mean(fscore), numpy.mean(fps),numpy.mean(fns)

"""# Testing"""

def test_data_generation(v,mu,ncom = 3, nob = 150, nview = 2, nob_imp = [50,50,50], S=[27., 20., 15.], beta = [1.,-1.,-5.], sigma = [1], sigmay = 1, X_dist = ["Gaussian"], y_dist = "Gaussian", seed = 12345):

  if len(X_dist) !=1 and len(X_dist) != len(X):
    raise ValueError("results: length of X_dist must be either one or the same as X")

  if len(sigma) !=1 and len(sigma) != len(X):
    raise ValueError("results: length of r_x must be either one or the same as X. Skip r_x if none of your X_dist is Negative Binomial")

  if len(X_dist) == 1:
    X_dist = X_dist*nview

  if len(sigma) == 1:
    sigma = sigma*nview

  valid = ["Gaussian", "Binomial", "Poisson", "Negative Binomial"]
  if any([X_dist_1 not in valid for X_dist_1 in X_dist]):
    raise ValueError("results: X_dist must be one of %r." % valid)

  if y_dist not in valid:
    raise ValueError("results: y_dist must be one of %r." % valid)

  if any([X_dist_1 == "Negative Binomial" and sigma1 <= 0 for X_dist_1, sigma1 in zip(X_dist,sigma)]):
    raise ValueError("results: sigma must be positive when X_dist is Negative Binomial")
  if y_dist == "Negative Binomial" and sigmay <=0:
    raise ValueError("results: sigmay must be positive when y_dist is Negative Binomial")

  generation_x_func = [generation_func_assign(X_dist_1) for X_dist_1 in X_dist]
  generation_y_func = generation_func_assign(y_dist)

  torch.manual_seed(seed)

  # add some criterions to verify inputs:
  # nob == numpy.sum(nob_imp)
  # nvar[d] >= numpy.sum(nvar_imp[d])
  # len(nvar) == len(nvar_imp) == nview
  # len(S) == len(beta) == len(nob_imp) == nvar_imp[d] == ncom

  # transfer v and mu to tensor
  v = [torch.tensor(v[d], dtype = torch.float) for d in range(nview)]
  mu = [torch.tensor(mu[d], dtype = torch.float) for d in range(nview)]

  # each entry of u is from an iid random uniform (0.5,1)
  u = 0.5 + 0.5*torch.rand(nob,ncom)


  # generate w randomly
  numpy.random.seed(seed)
  row_ind = numpy.split(numpy.random.choice(nob,size=nob,replace=False),numpy.cumsum(nob_imp))
  row_ind.pop()

  w = torch.zeros(nob,ncom)
  for k in range(ncom):
    w[row_ind[k],k] = 1

  S_tensor = torch.diag(torch.tensor(S))
  psi = [torch.matmul(torch.ones(nob,1), torch.reshape(mu1,(1,-1))) + torch.matmul(torch.matmul((w*u),S_tensor),torch.transpose(v1,0,1)) for v1,mu1 in zip(v,mu)]

  X = [generation_x_func_1(psi1, sigma1) for generation_x_func_1,psi1,sigma1 in zip(generation_x_func,psi,sigma)]
  #X = [psi1 +  sigma * torch.randn(nob,nvar_1) for psi1,nvar_1 in zip(psi,nvar)]

  beta = torch.tensor(beta)
  psiy = torch.reshape(torch.matmul(w,beta),(-1,1))
  #y = psiy + sigmay * torch.randn(nob,1)
  y = generation_y_func(psiy, sigmay)

  u_mat = u.detach().numpy()
  S_mat = S_tensor.detach().numpy()
  v_mat = [v[d].detach().numpy() for d in range(nview)]
  w_mat = w.detach().numpy()
  beta_mat = beta.detach().numpy()
  mu_mat = [mu[d].detach().numpy() for d in range(nview)]
  X_mat = [X[d].detach().numpy() for d in range(nview)]
  y_mat = y.detach().numpy()
  psi_mat = [psi[d].detach().numpy() for d in range(nview)]
  psiy_mat = psiy.detach().numpy()

  return {'u':u_mat, 'S': S_mat, 'v': v_mat, 'w': w_mat, 'beta': beta_mat, 'mu': mu_mat, 'X': X_mat, 'y': y_mat, 'true_rols': row_ind, 'psix':psi_mat, 'psiy':psiy_mat}

def test_data_generation_v2(v,mu,beta_e, ncom = 3, nob = 150, X_e = None, nview = 2, nob_imp = [50,50,50], S=[27., 20., 15.], beta = [1.,-1.,-5.], sigma = [1], sigmay = 1, X_dist = ["Gaussian"], y_dist = "Gaussian", seed = 12345):

  if len(X_dist) !=1 and len(X_dist) != len(X):
    raise ValueError("results: length of X_dist must be either one or the same as X")

  if len(sigma) !=1 and len(sigma) != len(X):
    raise ValueError("results: length of r_x must be either one or the same as X. Skip r_x if none of your X_dist is Negative Binomial")

  if len(X_dist) == 1:
    X_dist = X_dist*nview

  if len(sigma) == 1:
    sigma = sigma*nview

  valid = ["Gaussian", "Binomial", "Poisson", "Negative Binomial"]
  if any([X_dist_1 not in valid for X_dist_1 in X_dist]):
    raise ValueError("results: X_dist must be one of %r." % valid)

  if y_dist not in valid:
    raise ValueError("results: y_dist must be one of %r." % valid)

  if any([X_dist_1 == "Negative Binomial" and sigma1 <= 0 for X_dist_1, sigma1 in zip(X_dist,sigma)]):
    raise ValueError("results: sigma must be positive when X_dist is Negative Binomial")
  if y_dist == "Negative Binomial" and sigmay <=0:
    raise ValueError("results: sigmay must be positive when y_dist is Negative Binomial")

  generation_x_func = [generation_func_assign(X_dist_1) for X_dist_1 in X_dist]
  generation_y_func = generation_func_assign(y_dist)

  torch.manual_seed(seed)

  # add some criterions to verify inputs:
  # nob == numpy.sum(nob_imp)
  # nvar[d] >= numpy.sum(nvar_imp[d])
  # len(nvar) == len(nvar_imp) == nview
  # len(S) == len(beta) == len(nob_imp) == nvar_imp[d] == ncom

  # transfer v and mu to tensor
  v = [torch.tensor(v[d], dtype = torch.float) for d in range(nview)]
  mu = [torch.tensor(mu[d], dtype = torch.float) for d in range(nview)]

  # each entry of u is from an iid random uniform (0.5,1)
  u = 0.5 + 0.5*torch.rand(nob,ncom)


  # generate w randomly
  numpy.random.seed(seed)
  row_ind = numpy.split(numpy.random.choice(nob,size=nob,replace=False),numpy.cumsum(nob_imp))
  row_ind.pop()

  w = torch.zeros(nob,ncom)
  for k in range(ncom):
    w[row_ind[k],k] = 1

  S_tensor = torch.diag(torch.tensor(S))
  psi = [torch.matmul(torch.ones(nob,1), torch.reshape(mu1,(1,-1))) + torch.matmul(torch.matmul((w*u),S_tensor),torch.transpose(v1,0,1)) for v1,mu1 in zip(v,mu)]

  X = [generation_x_func_1(psi1, sigma1) for generation_x_func_1,psi1,sigma1 in zip(generation_x_func,psi,sigma)]
  #X = [psi1 +  sigma * torch.randn(nob,nvar_1) for psi1,nvar_1 in zip(psi,nvar)]

  beta = torch.tensor(beta)

  if beta_e is not None:
    if X_e is None:
      nvar_e = beta_e.shape[0]
      X_e = 0.5 + 0.5*torch.rand(nob,nvar_e)
    beta_all = torch.cat((beta,beta_e),0)
    w_e = torch.cat((w,X_e),1)
  else:
    X_e = None
    w_e = w
    beta_all = beta

  psiy = torch.reshape(torch.matmul(w_e,beta_all),(-1,1))
  #y = psiy + sigmay * torch.randn(nob,1)
  y = generation_y_func(psiy, sigmay)

  u_mat = u.detach().numpy()
  S_mat = S_tensor.detach().numpy()
  v_mat = [v[d].detach().numpy() for d in range(nview)]
  w_mat = w.detach().numpy()
  beta_all_mat = beta_all.detach().numpy()
  mu_mat = [mu[d].detach().numpy() for d in range(nview)]
  X_mat = [X[d].detach().numpy() for d in range(nview)]
  X_e_mat = X_e.detach().numpy()
  y_mat = y.detach().numpy()
  psi_mat = [psi[d].detach().numpy() for d in range(nview)]
  psiy_mat = psiy.detach().numpy()

  return {'u':u_mat, 'S': S_mat, 'v': v_mat, 'w': w_mat, 'beta': beta_all_mat, 'mu': mu_mat, 'X': X_mat, 'X_e': X_e_mat, 'y': y_mat, 'true_rols': row_ind, 'psix':psi_mat, 'psiy':psiy_mat}

def obj_func_x(X,u,v,w,mu, r_x=[0], X_dist = ["Gaussian"]):
  if len(X_dist) !=1 and len(X_dist) != len(X):
    raise ValueError("results: length of X_dist must be either one or the same as X")

  if len(r_x) !=1 and len(r_x) != len(X):
    raise ValueError("results: length of r_x must be either one or the same as X. Skip r_x if none of your X_dist is Negative Binomial")

  if len(X_dist) == 1:
    X_dist = X_dist*len(X)

  if len(r_x) == 1:
    r_x = r_x*len(X)

  valid = ["Gaussian", "Binomial", "Poisson", "Negative Binomial"]
  if any([X_dist_1 not in valid for X_dist_1 in X_dist]):
    raise ValueError("results: X_dist must be one of %r." % valid)

  if any([X_dist_1 == "Negative Binomial" and r_x_1 <= 0 for X_dist_1, r_x_1 in zip(X_dist,r_x)]):
    raise ValueError("results: r_x must be positive when X_dist is Negative Binomial")

  gx_func = [g_func_assign(X_dist_1) for X_dist_1 in X_dist]

  nob = u.shape[0]
  def psix_func(v_1,mu_1):
    return(torch.matmul(torch.ones(nob,1),torch.reshape(mu_1,(1,-1))) + torch.matmul(u*w,torch.transpose(v_1,0,1)))
  psia = [psix_func(v_1,mu_1) for v_1,mu_1 in zip(v,mu)]
  def lx_func(x_1,psi_1,r_1, gx_func_1):
    return(torch.mean(-torch.mul(x_1,psi_1)+gx_func_1(psi_1,r_1)))
  lx = [lx_func(x_1,psi_1,r_1,gx_func_1) for x_1,psi_1,r_1,gx_func_1 in zip(X,psia,r_x,gx_func)]
  return(sum(lx))

def _obj_func_x_fast(X, u, v, w, mu, r_x, gx_func):
  """Evaluate the prediction expression loss without repeated setup."""
  uw = u * w
  lx_sum = None
  for X_d, v_d, mu_d, r_d, gx in zip(X, v, mu, r_x, gx_func):
    psi = torch.addmm(mu_d.view(1, -1), uw, v_d.transpose(0, 1))
    term = torch.mean(-X_d * psi + gx(psi, r_d))
    lx_sum = term if lx_sum is None else lx_sum + term
  return lx_sum

def set_zero_grad_uw(u_hat,w_hat):
  if(w_hat.grad is not None):
    w_hat.grad.data.zero_()

  u_hat.grad.data.zero_()

def initialize_uw(X,ncom, seed = 1729, r_x=[0],X_dist = ["Gaussian"]):
  if len(X_dist) !=1 and len(X_dist) != len(X):
    raise ValueError("results: length of X_dist must be either one or the same as X")

  if len(r_x) !=1 and len(r_x) != len(X):
    raise ValueError("results: length of r_x must be either one or the same as X. Skip r_x if none of your X_dist is Negative Binomial")

  if len(X_dist) == 1:
    X_dist = X_dist*len(X)

  if len(r_x) == 1:
    r_x = r_x*len(X)

  valid = ["Gaussian", "Binomial", "Poisson", "Negative Binomial"]
  if any([X_dist_1 not in valid for X_dist_1 in X_dist]):
    raise ValueError("results: X_dist must be one of %r." % valid)


  if any([X_dist_1 == "Negative Binomial" and r_x_1 <= 0 for X_dist_1, r_x_1 in zip(X_dist,r_x)]):
    raise ValueError("results: r_x must be positive when X_dist is Negative Binomial")

  x_transformation = [transformation_func_assign(X_dist_1) for X_dist_1 in X_dist]
  #y_transformation = transformation_func_assign(y_dist)

  nview = len(X)
  nob = X[0].shape[0]
  def ncol_fun(x):
    return(x.shape[1])
  nvar = [ncol_fun(x) for x in X]
  nvar_grp = numpy.repeat(list(range(nview)), nvar)
  nvar_ind = [numpy.where(nvar_grp==x) for x in list(range(nview))]
  nvar_ind
  X_tranformed = [x_transformation1(X1,r_x1) for x_transformation1,X1,r_x1 in zip(x_transformation, X, r_x)]
  x = torch.cat(X_tranformed,dim=1)
  svd_u,svd_S,svd_v = numpy.linalg.svd(x.detach().numpy(), full_matrices=True)

  torch.manual_seed(seed)
  #w_hat = torch.rand(nob, ncom, requires_grad=True)
  w_hat = torch.ones(nob, ncom, requires_grad=True)
  V_hat_mat = svd_v
  v_hat_mat = [numpy.transpose(numpy.asmatrix(V_hat_mat[list(range(ncom)),:][:,ind_list])) for ind_list in nvar_ind]
  sv_hat_mat = [numpy.matmul(v_hat_mat[d], numpy.diag(svd_S[range(ncom)])) for d in range(nview)]
  v_hat = [torch.tensor(v,requires_grad=True) for v in sv_hat_mat]
  # u_hat_mat = numpy.matmul(svd_u,numpy.diag(svd_S))[:,list(range(ncom))]
  u_hat_mat = svd_u[:,list(range(ncom))]
  u_hat = torch.tensor(u_hat_mat, requires_grad=True)
  # mu_hat = [torch.randn(n, requires_grad=True) for n in nvar]
  mu_hat = [torch.zeros(n, requires_grad=True) for n in nvar]
  #beta_hat = torch.rand(ncom, requires_grad=True)
  beta_hat = torch.zeros(ncom, requires_grad=True)

  return u_hat,w_hat, obj_func_x(X,u_hat,v_hat,w_hat,mu_hat, r_x = r_x, X_dist = X_dist)

def predict_uw(X, ncom, v_hat, mu_hat, maxit_large = 50000, tol = 1E-5, step = 1E-2, seed = 1729, r_x=[0], X_dist = ["Gaussian"], verbose = False):

  if len(X_dist) !=1 and len(X_dist) != len(X):
    raise ValueError("results: length of X_dist must be either one or the same as X")

  if len(r_x) !=1 and len(r_x) != len(X):
    raise ValueError("results: length of r_x must be either one or the same as X. Skip r_x if none of your X_dist is Negative Binomial")

  if len(X_dist) == 1:
    X_dist = X_dist*len(X)

  if len(r_x) == 1:
    r_x = r_x*len(X)

  valid = ["Gaussian", "Binomial", "Poisson", "Negative Binomial"]
  if any([X_dist_1 not in valid for X_dist_1 in X_dist]):
    raise ValueError("results: X_dist must be one of %r." % valid)

  if any([X_dist_1 == "Negative Binomial" and r_x_1 <= 0 for X_dist_1, r_x_1 in zip(X_dist,r_x)]):
    raise ValueError("results: r_x must be positive when X_dist is Negative Binomial")

  nview = len(X)
  X = [torch.tensor(X[d], dtype = torch.float) for d in range(nview)]
  v_hat = [torch.tensor(v_hat[d], dtype = torch.float) for d in range(nview)]
  mu_hat = [torch.tensor(mu_hat[d], dtype = torch.float) for d in range(nview)]

  u_hat,w_hat, obj_init = initialize_uw(X, ncom, seed = seed, r_x = r_x, X_dist = X_dist)

  gx_func = [g_func_assign(d) for d in X_dist]

  loss_record = numpy.zeros(maxit_large+1)
  with torch.no_grad():
    u_hat.data = u_hat.data.to(torch.float32)
    w_hat.data = w_hat.data.to(torch.float32)

  loss_current = _obj_func_x_fast(X, u_hat, v_hat, w_hat, mu_hat, r_x, gx_func)
  loss_record[0] = loss_current.detach().item()

  rel_change_record = numpy.zeros(maxit_large)
  for i in range(1,maxit_large):

    loss_current.backward()
    with torch.no_grad():
      u_hat.data.sub_(u_hat.grad, alpha=step)
      u_hat.data.div_(u_hat.data.norm(dim=0, keepdim=True).clamp_min(1e-12))
    set_zero_grad_uw(u_hat,w_hat)

    loss_current = _obj_func_x_fast(X, u_hat, v_hat, w_hat, mu_hat, r_x, gx_func)
    loss_current.backward()
    with torch.no_grad():
      w_hat.data.copy_(prob_simp_rows(w_hat - step * w_hat.grad, 1))
    set_zero_grad_uw(u_hat,w_hat)

    loss_current = _obj_func_x_fast(X, u_hat, v_hat, w_hat, mu_hat, r_x, gx_func)
    loss_record[i] = loss_current.detach().item()
    loss_relative_change = abs(loss_record[i] - loss_record[i-1]) / abs(loss_record[i-1])
    rel_change_record[i] = loss_relative_change

    if verbose:
      print("loss function, Relative change", loss_record[i], loss_relative_change)

    if loss_relative_change <= tol:
        print("exit for convergence")
        break

    if any(all_zero(v_hat_1) for v_hat_1 in v_hat):
        print("exit for zeros")
        break
  u_hat_mat = u_hat.detach().numpy()
  w_hat_mat = w_hat.detach().numpy()


  return {'u': u_hat_mat, 'w': w_hat_mat, 'loss': loss_record, 'loss_change': rel_change_record}

# print(obj_func_x(X,u_hat,v_hat,w_hat,mu_hat, r_x = r_x, X_dist = X_dist))
# 3min39s

def assign_sample_cluster_info(info):
  data = info.transpose()
  grouped_ids = {}
  for k in range(len(data)):
    class_label = data[k]
    if class_label not in grouped_ids:
      #grouped_ids[class_label] = {'sample': []}
      grouped_ids[class_label] = []
    #grouped_ids[class_label]['sample'].append(k)
    grouped_ids[class_label].append(k)
  return grouped_ids
