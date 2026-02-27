import numpy as np
from scipy.stats import multivariate_normal

def gaussian_sampler_within_boundary(num_samples, mean, cov, boundary_func):
    samples = []
    
    # Create multivariate normal distribution
    mvn = multivariate_normal(mean, cov)
    
    while len(samples) < num_samples:
        # Sample from the multivariate normal distribution
        candidate = mvn.rvs()
        
        # Check if the sample is within the boundary and within [-1, 1] for all coordinates
        if boundary_func(candidate) > 0 and all(-1 <= c <= 1 for c in candidate):
            samples.append(candidate)
    
    return np.array(samples)

# Define the boundary function
def logit_GO_0005249(z):
    z0, z1, z2 = z
    return (-7.8248*z0 - 12.6718*z1 + 2.0738*z2 + 1.8117*z0**2 + 3.0004*z0*z1 - 1.2908*z0*z2 + 2.1880*z1**2 + 
            1.0425*z1*z2 + 0.8621*z2**2 - 8.6214*z0**3 - 8.0148*z0**2*z1 + 1.7117*z0**2*z2 + 7.1700*z0*z1**2 - 
            6.1451*z0*z1*z2 - 3.7895*z0*z2**2 - 5.5236*z1**3 + 0.8515*z1**2*z2 - 1.5402*z1*z2**2 + 7.8092*z2**3 + 
            0.0854*z0**4 + 8.3772*z0**3*z1 - 0.3881*z0**3*z2 + 0.5431*z0**2*z1**2 - 1.5843*z0**2*z1*z2 + 
            4.2198*z0**2*z2**2 - 5.6861*z0*z1**3 + 6.1299*z0*z1**2*z2 - 4.0736*z0*z1*z2**2 - 5.2749*z0*z2**3 - 
            5.4420*z1**4 - 3.5998*z1**3*z2 + 7.3059*z1**2*z2**2 + 4.3095*z1*z2**3 - 2.9216*z2**4 - 8.9219)

# Example usage
num_samples = 1000
mean = np.zeros(3)  # Adjust as needed
cov = np.eye(3)  # Adjust as needed

samples = gaussian_sampler_within_boundary(num_samples, mean, cov, logit_GO_0005249)
print(samples)