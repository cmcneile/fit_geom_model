#!/usr/bin/env python

# https://jekel.me/2021/A-better-way-to-fit-Ellipsoids/
#
#  Bootstrap
#

noboot = 20

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import sys
import random
from random import choices
import math

#in_file = "filtered_point_cloud_Segmentation_right_eye.npy"
#in_file = "neg_filtered_point_cloud_Segmentation_right_eye.npy"
#in_file = "point_cloud_Segmentation_right_eye.npy"
#in_file = "point_cloud_ellipsoid_a=1_b=2_c=3.npy"
#in_file = "point_cloud_noisy_sigma=0.1_ellipsoid_a=1_b=2_c=3.npy"
#in_file = "filtered_ycut=0_point_cloud_Segmentation_right_eye.npy"
#in_file = "POINT_noisy_sigma=0.1_ellipsoid_a=1_b=2_c=3.npy"
#in_file = "noisy_sigma=0.1_sphere_R=2.npy"
in_file = "noisy_sigma=0.1_ellipsoid_a=1_b=2_c=3.npy"

# the directory where the data file are stored
in_dir = "../MC_eye_model/data/"



do_boot = True
#do_boot = False

## --------------------------------------------------

in_file_dir = in_dir + in_file

print("Loading point cloud from ", in_file_dir)
with open( in_file_dir , 'rb') as f:
    points = np.load(f)



print(points.shape)



x = points[:,0]
y = points[:,1]
z = points[:,2]
print("Shape x = ", x.shape )
print("Shape y = ", y.shape )
print("Shape z = ", z.shape )

print("Adjusting means ")
x = x - x.mean()
y = y - y.mean()
z = z - z.mean()


ndata = len(x)

#sys.exit(0)


import jax.numpy as jnp
from jax import grad
from jax import random
#from jax.config import config
#config.update('jax_enable_x64', True)
key = random.PRNGKey(0)

gamma_guess = np.random.random(6)
gamma_guess[0] = x.mean()
gamma_guess[1] = y.mean()
gamma_guess[2] = z.mean()

if 0 :
  gamma_guess[3] = x.max()
  gamma_guess[4] = y.max()
  gamma_guess[5] = z.max()

if 1 :
 gamma_guess[3] = 1.5
 gamma_guess[4] = 1.5
 gamma_guess[5] = 1.5



print('Range of x ', x.min() , "to" , x.max() )
print('Range of x ', y.min() , "to" , y.max() )
print('Range of x ', z.min() , "to" , z.max() )

print("Initial guess of parameters")
for gamma_guess_ in gamma_guess :
  print(gamma_guess_)

print(" ") 


#
#  Full sample
#
def predict(gamma):
    """
     (x-x0)**2/a**2 +  (y-y0)**2/b**2 +  (z-z0)**2/c**2 = 1

    """

    # compute f hat
    x0 = gamma[0]
    y0 = gamma[1]
    z0 = gamma[2]
    a2 = gamma[3]**2
    b2 = gamma[4]**2
    c2 = gamma[5]**2
    zeta0 = (x - x0)**2 / a2
    zeta1 = (y - y0)**2 / b2
    zeta2 = (z - z0)**2 / c2
    return zeta0 + zeta1 + zeta2


def loss(g):
    # compute mean squared error
    pred = predict(g)
    target = jnp.ones_like(pred)
    mse = jnp.square(pred-target).mean()
    return mse


def residual(g):
    # compute mean squared error
    pred = predict(g)
    target = jnp.ones_like(pred)
#    mse = jnp.square(pred-target)
    mse = pred-target
    r_store = [] 
    for x_,y_,z_ in zip(x,y,z) :
       r_ = math.sqrt(x_**2 + y_**2 + z_**2)  
       r_store.append(r_)

    print("Residual check ", len(r_store), len(mse) )
       
    return mse,r_store




#
#  Bootstrap sample
#
def predict_boot(gamma):
    """
     (x-x0)**2/a**2 +  (y-y0)**2/b**2 +  (z-z0)**2/c**2 = 1

    """

    # compute f hat
    x0 = gamma[0]
    y0 = gamma[1]
    z0 = gamma[2]
    a2 = gamma[3]**2
    b2 = gamma[4]**2
    c2 = gamma[5]**2
    zeta0 = (xb - x0)**2 / a2
    zeta1 = (yb - y0)**2 / b2
    zeta2 = (zb - z0)**2 / c2
    return zeta0 + zeta1 + zeta2


def loss_boot(g):
    # compute mean squared error
    pred = predict_boot(g)
    target = jnp.ones_like(pred)
    mse = jnp.square(pred-target).mean()
    return mse



print(loss(gamma_guess))
print(grad(loss)(gamma_guess))

from scipy.optimize import fmin_bfgs

res = fmin_bfgs(
    loss,
    gamma_guess,
    fprime=grad(loss),
    norm=2.0,
    args=(),
    gtol=1e-17,
    maxiter=None,
    full_output=1,
    disp=1,
    retall=0,
    callback=None
)
#print(res)

#print(type(res))
#print("MSE = " , res[0])
print("MSE = " , res[1])
MSE = res[1]
#print("MSE = " , res[2])
#print("MSE = " , res[3])
print("Function evaluations = " , res[4])
print("Derivative evaluations = " , res[5])

full_res = res

print("Fit model")
print(predict.__doc__)


print("Summary fit results")
print(f"FIT, x_0 = {res[0][0]:.2f} mm" )
print(f"FIT, y_0 = {res[0][1]:.2f} mm" )
print(f"FIT, z_0 = {res[0][2]:.2f} mm" )

print(f"FIT, a = {res[0][3]:.1f} mm" )
print(f"FIT, b = {res[0][4]:.1f} mm" )
print(f"FIT, c = {res[0][5]:.1f} mm" )

#
#  Starting the boostrap analysis
#

gamma_guess[0] = res[0][0]
gamma_guess[1] = res[0][1]
gamma_guess[2] = res[0][2]

gamma_guess[3] = res[0][3]
gamma_guess[4] = res[0][4]
gamma_guess[5] = res[0][5]



res,rr = residual(gamma_guess)

##print(res)
plt.plot(rr, res)
plt.xlabel("r")
plt.ylabel("Residual")

plt.show()

# https://onelinerhub.com/python-matplotlib/how-to-plot-3d-heatmap
from pylab import cm

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

color_map = cm.ScalarMappable(cmap=cm.Reds_r)
color_map.set_array(res)

img = ax.scatter(x, y, z, s=1, color='red')
plt.colorbar(color_map,ax=plt.gca())

plt.show()




if not do_boot :
  sys.exit(0)

# -------------------------------------------


#ndata = 10

if 0 :
  print("x = " , x)
  print("y = " , y)
  print("z = " , z)

print("Number of bootstrap samples = ", noboot)
print("Number of pounts = " , ndata)

a_sample = []
b_sample = []
c_sample = []

i_all = [ i_ for i_ in range(0,ndata) ]
#print("DEBUG" , i_all)

xb = np.array([ 0.0 for i in range(0,ndata) ])
yb = np.array([ 0.0 for i in range(0,ndata) ])
zb = np.array([ 0.0 for i in range(0,ndata) ])

a_sample = []
b_sample = []
c_sample = [] 

print("DEBUG gamma_guess = ", gamma_guess )

for iboot in range(0,noboot):
    print("Working on bootstrap sample " , iboot)

    #  create the bootstrap sample
    i_sample = choices(i_all,k=ndata)
#    print(i_sample)
#    print(" ")
    for i in range(0,ndata):
        xb[i] = x[ i_sample[i] ]
        yb[i] = y[ i_sample[i] ]
        zb[i] = z[ i_sample[i] ] 
#        print("DD", i,  i_sample[i]  ,  z[ i_sample[i] ],  "==>", zb[i])
        #        print(xb[i], yb[i], zb[i])

    resB = fmin_bfgs(
        loss_boot,
        gamma_guess,
        fprime=grad(loss_boot),
#        norm=2.0,
        args=(),
#        gtol=1e-17,
        maxiter=None,
        full_output=1,
        disp=0,
#        retall=0,
        callback=None
    )

    if 1 :
      print(f"BFIT, a = {resB[0][3]:.3f} mm" )
      print(f"BFIT, b = {resB[0][4]:.3f} mm" )
      print(f"BFIT, c = {resB[0][5]:.3f} mm" )

    a_sample.append(resB[0][3])
    b_sample.append(resB[0][4])
    c_sample.append(resB[0][5])

# print results

err_a = np.std( np.array( a_sample ))
err_b = np.std( np.array( b_sample ))
err_c = np.std( np.array( c_sample ))

print("Input ", in_file )
print("MSE = " , MSE )
#print("a = " , full_res[0][3] )
print(f"FIT, a = {full_res[0][3]:.3f} +/- {err_a:.3f} mm" )
print(f"FIT, b = {full_res[0][4]:.3f} +/- {err_b:.3f} mm" )
print(f"FIT, c = {full_res[0][5]:.3f} +/- {err_c:.3f} mm" )
