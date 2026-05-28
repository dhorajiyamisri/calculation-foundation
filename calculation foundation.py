import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from numpy.linalg import norm, det, inv, eig, svd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA

# create dataset

np.random.seed(42)
n = 20

data = {
    "Maths": np.random.randint(40, 100, n),
    "Science": np.random.randint(45, 100, n),
    "English": np.random.randint(35, 100, n),
    "Gujrati": np.random.randint(30, 100, n)
}

df = pd.DataFrame(data)
print("STUDENT DATASET")
print(df.head())

# save csv
df.to_csv("student.scores_csv", index=False)
print("/nCSV FILE SAVED")

# PART A:
# 1
v1 = df.iloc[0].values
v2 = df.iloc[1].values

print("\nVector 1 =", v1)
print("Vector 2 =", v2)

# 2.COMPUTE
norm1 = norm(v1, 1)
norm2 = norm(v1)

print("\nNorm-1 =", norm1)
print("Norm-2 =", norm2)

# DOT PRODUCT
dot_product = np.dot(v1, v2)
print("\nDot Product =", dot_product)

# CROSS PRODUCT
cross_product = np.cross(v1[:3], v2[:3])
print("\nCross Product =", cross_product)

# 3.VECTOR PROJECTION
projection = (np.dot(v1, v2) / np.dot(v2, v2)) * v2
print("\nProjection of v1 onto v2 =")
print(projection)

# PART B:

#CONVERT DATA SET INTO MATRIX

A = df.values
print("\nMatrix A")
print(A)

# MATRIX ADDITION
addition = A + A

print("\nMatrix Addition")
print(addition)

#MATRIX MULTIPLICATION

multiplication = np.dot(A.T, A)

print("\nMatrix Multiplication")
print(multiplication)

# TRANSPOSE
transpose = A.T

print("\nTranspose Matrix")
print(transpose)

# DETERMINENT
# Use first 4x4 matrix

square_matrix = A[:4, :4]

determinant = det(square_matrix)

print("\nDeterminant =", determinant)

# INVERSE MATRIX
if determinant != 0:
    inverse_matrix = inv(square_matrix)

    print("\nInverse Matrix")
    print(inverse_matrix)
    
# PART C:
print("/n LINE EXPLANATION")
print("2D = Line")
print("3D = Plane")
print("4D+ = Hyperplane")

print("\nHigher dimensions help machine learning models")
print("understand complex dataset.")

# PART D
# COVARIANCE MATRIX

cov_matrix = np.cov(A.T)
print("\nCovariance Matrix")
print(cov_matrix)

# eigenvalues & eigevectors
eigen_values, eigen_vector = eig(cov_matrix)
print("\nEigen Values")
print(eigen_values)

print("\nEigen Vectors")
print(eigen_values)

# LU Decomposition
from scipy.linalg import lu
P, L, U = lu(square_matrix)

print("\nL Matrix")
print(L)

print("\nU Matrix")
print(U)

# singular value decomposition
U, S,  VT = svd(A)

print("\nSingular Values")
print(S)

# PART E:
pca = PCA(n_components=2)
pca_result = pca.fit_transform(A)

print("\nPCA RESULT")
print(pca_result[:5])

# plot pca
plt.scatter(pca_result[:,0], pca_result[:,1])
plt.title("PCA Visulization")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.show()

# LDA
average_marks = df.mean(axis=1)
lables = np.where(average_marks >= average_marks.mean(),
                  "Above Average",
                  "Below Average")

# LDA
lda = LDA(n_components=1)
lda_result = lda.fit_transform(A,lables)

print("\nLDA RESULT")
print(lda_result[:5])

# plot LDA
plt.scatter(lda_result, 
            np.zeros(len(lda_result)))
plt.title("LDA Visulazation")
plt.show()


# THEROY NOTES:
# 1. Vector:
# Collection of numbers.

# 2. Dot Product:
# Measures similarity between vectors.

# 3. Cross Product:
# Produces perpendicular vector.

# 4. Norm:
# Length of vector.

# 5. Matrix:
# Collection of rows and columns.

# 6. Determinant:
# Scalar value of matrix.

# 7. Inverse Matrix:
# Reverse form of matrix.

# 8. Eigenvalues:
# Measure variance importance.

# 9. Eigenvectors:
# Direction of variance.

# 10. PCA:
# Reduces dimensions.

# 11. LDA:
# Used for classification.

# 12. SVD:
# Matrix decomposition technique.


    
    

    
    
    
    