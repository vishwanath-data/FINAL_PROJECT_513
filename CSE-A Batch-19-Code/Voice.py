#========================== IMPORT PACKAGES ==========================

import numpy as np 
import pandas as pd
from tkinter.filedialog import askopenfilename
import warnings
warnings.filterwarnings('ignore')

#============================ INPUT DATA  ==========================


print("----------------------------------------------")
print("INPUT DATA ")
print("----------------------------------------------")
print()

filename = askopenfilename()



inp_x = np.fromfile(filename)
import matplotlib.pyplot as plt 
yy = np.arange(0,100)
y = yy.astype('float')
plt.plot(inp_x[0:100])
plt.xlabel('Samples')
plt.ylabel('Amplitude')
plt.title('Input Signal')
plt.show()

xx = np.fromfile(filename)
x_input = xx[0:100]


# ===================== PREPROCESSING ========================

# FIR

from numpy import cos, sin, pi, absolute, arange
from scipy.signal import kaiserord, lfilter, firwin, freqz
from pylab import figure, clf, plot, xlabel, ylabel, xlim, ylim, title, grid, axes, show

#------------------------------------------------
# Create a signal for demonstration.
#------------------------------------------------

sample_rate = 100.0
nsamples = len(inp_x)
t = arange(nsamples) / sample_rate

#------------------------------------------------
# Create a FIR filter and apply it to x.
#------------------------------------------------

nyq_rate = sample_rate / 2.0

width = 5.0/nyq_rate

ripple_db = 60.0

N, beta = kaiserord(ripple_db, width)

cutoff_hz = 10.0

taps = firwin(N, cutoff_hz/nyq_rate, window=('kaiser', beta))

filtered_x = lfilter(taps, 1.0, inp_x)

#------------------------------------------------
# Plot the FIR filter coefficients.
#------------------------------------------------

figure(1)
plot(taps, 'bo-', linewidth=2)
title('Filter Coefficients (%d taps)' % N)
grid(True)
plt.show()

#------------------------------------------------
# Plot the magnitude response of the filter.
#------------------------------------------------

figure(2)
clf()
w, h = freqz(taps, worN=8000)
plot((w/pi)*nyq_rate, absolute(h), linewidth=2)
xlabel('Frequency (Hz)')
ylabel('Gain')
title('Frequency Response')
ylim(-0.05, 1.05)
grid(True)

# Upper inset plot.
ax1 = axes([0.42, 0.6, .45, .25])
plot((w/pi)*nyq_rate, absolute(h), linewidth=2)
xlim(0,8.0)
ylim(0.9985, 1.001)
grid(True)

# Lower inset plot
ax2 = axes([0.42, 0.25, .45, .25])
plot((w/pi)*nyq_rate, absolute(h), linewidth=2)
xlim(12.0, 20.0)
ylim(0.0, 0.0025)
grid(True)
    
#------------------------------------------------
# Plot the original and filtered signals.
#------------------------------------------------

delay = 0.5 * (N-1) / sample_rate

figure(3)

t = t[0:100]
filtered_x = filtered_x[0:100]
plot(t, inp_x[0:100])
plot(t-delay, filtered_x, 'r-')

plot(t[N-1:]-delay, filtered_x[N-1:], 'g', linewidth=4)

xlabel('t')
grid(True)

plt.show()


# ================== DATA SPLITTING  ========================

import os 

from sklearn.model_selection import train_test_split


fake_1 = os.listdir('Dataset/Voice/FAKE/')
real= os.listdir('Dataset/Voice/REAL/')




dot= []
labels = []
for ss in fake_1:
    try:

        sig_1 = np.fromfile('Dataset/Voice/FAKE' + "/" + ss)
        sig_1 = sig_1[0:100]

        dot.append(sig_1)
        labels.append(1)
    except:
        None
        
for ss in real:
    try:
        sig_1 = np.fromfile('Dataset/Voice/REAL/' + "/" + ss)
        sig_1 = sig_1[0:100]

        dot.append(sig_1)
        labels.append(2)
    except:
        None


x_train, x_test, y_train, y_test = train_test_split(dot,labels,test_size = 0.3, random_state = 101)
 
 
print("----------------------------------------------")
print("DATA SPLITTING")
print("----------------------------------------------")
print()

print("Total No.of data        =", len(dot))
print("Total No.of train data  =", len(x_train))
print("Total No.of test data   =", len(x_test))
    


    #================= PREDICTION ========================
    
print("----------------------------------------------")
print("PREDICTION --- DISEASE PREDICTION  ")
print("----------------------------------------------")
print()
    
Total_length = len(fake_1) + len(real) 


temp_data1  = []


for ijk in range(0,Total_length):
    # print(ijk)
    temp_data = int((np.mean(dot[ijk])) == (np.mean(x_input)))
    temp_data1.append(temp_data)


temp_data1 =np.array(temp_data1)

zz = np.where(temp_data1==1)

if labels[zz[0][0]] == 1:
    print('-------------------')
    print(' Identified - FAKE')
    print('-------------------')

elif labels[zz[0][0]] == 2:
    print('-------------------')
    print(' Identified - REAL')    
    print('-------------------')












