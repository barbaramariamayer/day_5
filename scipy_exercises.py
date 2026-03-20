import numpy as np
import matplotlib.pyplot as plt
from scipy import linalg, stats



print("=== Linear Algebra ===")

#a
A = np.array([
    [1, -2, 3],
    [4,  5, 6],
    [7,  1, 9]
])

print("A =")
print(A)

# b
b = np.array([1, 2, 3])


print("\nb =")
print(b)

# c
x = linalg.solve(A, b)

print("\nSolution x to A x = b:")
print(x)

# d
check = A @ x
print("\nCheck A @ x:")
print(check)
print(np.allclose(np.dot(A, x), b))
# e
np.random.seed(42)
B = np.random.randint(0, 10, size=(3, 3)).astype(float)

print("\nRandom matrix B =")
print(B)

X = linalg.solve(A, B)

print("\nSolution X to A X = B:")
print(X)

check_B = A @ X
print("\nCheck A @ X:")
print(check_B)
print("Matches B:", np.allclose(check_B, B))

# f
eigvals, eigvecs = linalg.eig(A)

print("\nEigenvalues of A:")
print(eigvals)

print("\nEigenvectors of A (columns):")
print(eigvecs)

# g
A_inv = linalg.inv(A)
A_det = linalg.det(A)

print("\nInverse of A:")
print(A_inv)

print("\nDeterminant of A:")
print(A_det)

# h
print("\nNorms of A:")
print("Frobenius norm =", linalg.norm(A, 'fro'))
print("1-norm         =", linalg.norm(A, 1))
print("2-norm         =", linalg.norm(A, 2))
print("inf-norm       =", linalg.norm(A, np.inf))
print("-1 norm        =", linalg.norm(A, -1))
print("-2 norm        =", linalg.norm(A, -2))
print("-inf norm      =", linalg.norm(A, -np.inf))


# Exercise subset 2

print("\n=== Statistics ===")

# a
mu = 4
poisson_rv = stats.poisson(mu=mu)

x_pois = np.arange(0, 15)

pmf_pois = poisson_rv.pmf(x_pois)
cdf_pois = poisson_rv.cdf(x_pois)
samples_pois = poisson_rv.rvs(size=1000)

plt.figure(figsize=(6, 4))
plt.stem(x_pois, pmf_pois, basefmt=" ")
plt.title("Poisson PMF (mu=4)")
plt.xlabel("x")
plt.ylabel("PMF")
plt.grid(True)
plt.show()

plt.figure(figsize=(6, 4))
plt.step(x_pois, cdf_pois, where='post')
plt.title("Poisson CDF (mu=4)")
plt.xlabel("x")
plt.ylabel("CDF")
plt.grid(True)
plt.show()

plt.figure(figsize=(6, 4))
plt.hist(samples_pois, bins=np.arange(-0.5, 15.5, 1), density=True, alpha=0.7)
plt.title("Histogram of 1000 Poisson Samples")
plt.xlabel("x")
plt.ylabel("Frequency")
plt.grid(True)
plt.show()


# b
# For a normal distribution, the correct term is PDF, not PMF.
mu_norm = 0
sigma_norm = 1
normal_rv = stats.norm(loc=mu_norm, scale=sigma_norm)

x_norm = np.linspace(-4, 4, 400)

pdf_norm = normal_rv.pdf(x_norm)
cdf_norm = normal_rv.cdf(x_norm)
samples_norm = normal_rv.rvs(size=1000)

plt.figure(figsize=(6, 4))
plt.plot(x_norm, pdf_norm)
plt.title("Normal PDF (mean=0, std=1)")
plt.xlabel("x")
plt.ylabel("PDF")
plt.grid(True)
plt.show()

plt.figure(figsize=(6, 4))
plt.plot(x_norm, cdf_norm)
plt.title("Normal CDF (mean=0, std=1)")
plt.xlabel("x")
plt.ylabel("CDF")
plt.grid(True)
plt.show()

plt.figure(figsize=(6, 4))
plt.hist(samples_norm, bins=30, density=True, alpha=0.7)
plt.title("Histogram of 1000 Normal Samples")
plt.xlabel("x")
plt.ylabel("Density")
plt.grid(True)
plt.show()


# c
# Example 1: same distribution
data1 = stats.norm(loc=0, scale=1).rvs(size=100)
data2 = stats.norm(loc=0, scale=1).rvs(size=100)

t_stat, p_value = stats.ttest_ind(data1, data2)

print("\nT-test for two samples from the SAME distribution:")
print("t-statistic =", t_stat)
print("p-value     =", p_value)

if p_value < 0.05:
    print("Reject H0: means are significantly different")
else:
    print("Fail to reject H0: no significant difference")

# Example 2: different distributions
data3 = stats.norm(loc=0, scale=1).rvs(size=100)
data4 = stats.norm(loc=1.0, scale=1).rvs(size=100)

t_stat2, p_value2 = stats.ttest_ind(data3, data4)

print("\nT-test for two samples from DIFFERENT distributions:")
print("t-statistic =", t_stat2)
print("p-value     =", p_value2)

if p_value2 < 0.05:
    print("Reject H0: means are significantly different")
else:
    print("Fail to reject H0: no significant difference")