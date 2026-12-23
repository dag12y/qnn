# Learning Spherical Harmonics with Variational Quantum Circuits: Encoding, Expressivity and Trainability

**Dagm Yibabe Girma**

## Abstract

A pure qubit represents a direction on the sphere exactly. Can a circuit recover a quadratic function of that direction? We derived population error minima for two measurement architectures and compared them with 45 validation-selected fits across three degree-two targets. With one Bloch copy and a unit Pauli readout, every circuit incurred an extra $1/3$ mean squared error (MSE) over predicting zero. A second copy and a CNOT reduced mean zonal MSE from 0.53333 to 0.06025, close to the attainable 0.05833. Learning a linear combination of nine correlations brought mean test root mean squared error (RMSE) below 0.0035 on every target, even with fixed quantum features. A classical fit in the known harmonic basis recovered all targets to floating-point precision. These small noiseless experiments isolate constraints imposed by encoding, measurement and initialization. They establish no quantum computational advantage.

## 1. Introduction

A variational quantum circuit is a sequence of gates with adjustable angles. A quantum neural network (QNN) uses measurements of that circuit to predict a label. Its useful capacity depends on which functions of the input survive the measurement. Spectral analyses of quantum models connect this question to the choice of data gates [1, 6].

The sphere gives a controlled test. A direction has two angular coordinates, which can be encoded together on one qubit or separately on two. Our three targets are even under reversal of direction, yet an ordinary qubit spin measurement is odd. We ask which encodings overcome this mismatch, how close learning gets to the best attainable function, and whether training quantum rotations adds value once a complete set of quadratic features is available.

![Three degree-two target functions](../artifacts/m7/targets.png)

*Figure 1. Analytical targets in their original units. From left to right, the zonal, non-zonal and mixed functions share one signed scale. Red and blue mark opposite signs on a sphere of fixed radius.*

<!-- page -->

## 2. Theoretical foundations

### 2.1 From a quantum state to a scalar prediction

A qubit is a unit vector $|\psi\rangle=\alpha|0\rangle+\beta|1\rangle$ in complex dimension two, up to a common phase. The Born probabilities $|\alpha|^2$ and $|\beta|^2$ sum to one. Tensor products describe independent preparations. A Hermitian observable $O$ has mean $\langle\psi|O|\psi\rangle$, a probability-weighted average of its eigenvalues. A Pauli measurement returns $+1$ or $-1$. Its mean is the difference of the two outcome probabilities.

The Pauli operators exchange the basis states ($X$), exchange them with phases $i$ and $-i$ ($Y$), or reverse the sign of the second amplitude ($Z$). Each satisfies $P^2=I$. Separating even and odd powers in its exponential gives the elementary rotations [5].

$$
R_P(w)=\exp(-iwP/2)=I\cos(w/2)-iP\sin(w/2),\qquad P\in\{X,Y,Z\}. \tag{1}
$$

The encoder prepares $|\psi(r)\rangle$ for direction $r$. The ansatz $U(w)$ uses the same parameters for all inputs. A controlled NOT (CNOT) maps the bits $(j,k)$ to $(j,j\oplus k)$ and can entangle superpositions. With a single expectation as the prediction, the model is

$$
f_w(r)=\langle\psi(r)|U(w)^\dagger O U(w)|\psi(r)\rangle. \tag{2}
$$

### 2.2 Differentiating measured outputs

Fix an input and all angles except one independent rotation slot $t$. Absorb preceding gates into the state and subsequent gates into an observable $A$. Put $c=\cos(t/2)$ and $s=\sin(t/2)$. Multiplication gives $R^\dagger A R=c^2A+s^2PAP+ics(PA-AP)$. Its expectation is $v(t)=a+b\cos t+d\sin t$ for real constants. Opposite quarter turns therefore recover its derivative exactly [2].

$$
v'(t)=-b\sin t+d\cos t=\frac{v(t+\pi/2)-v(t-\pi/2)}{2}. \tag{3}
$$

For $M$ measured values and $p$ quantum angles the Jacobian $J_{ij}=\partial v_i/\partial w_j$ has shape $M\times p$. Two shifted evaluations per angle supply whole columns. A central difference with small step $h$ uses the same pattern with divisor $2h$ and second-order truncation error, eventually limited by roundoff.

For example, measuring $Z$ after $R_Y(t)|0\rangle$ gives $\cos^2(t/2)-\sin^2(t/2)=\cos t$. At $t=\pi/3$ the prediction is $1/2$. The shifted values are $-\sqrt{3}/2$ and $\sqrt{3}/2$, giving a slope of $-\sqrt{3}/2$. This one-angle check isolates the quantum derivative from the learning objective.

### 2.3 The learning objective

For batch size $B$, prediction $f_i$ and target $g_i$, the loss and its output derivative are

$$
L=\frac{1}{B}\sum_{i=1}^B(f_i-g_i)^2,\qquad \frac{\partial L}{\partial f_i}=\frac{2(f_i-g_i)}{B}. \tag{4}
$$

Contract the expectation Jacobian with the upstream derivative using $J^T\nabla_v L$. Shifting the squared loss directly would fail even for $v(t)=\cos t$, since the two shifted squares coincide. A shared angle used in several gates can also generate higher frequencies. Each of our trainable angles occupies exactly one rotation slot.

<!-- page -->

## 3. Spherical geometry and harmonics

### 3.1 Coordinates and uniform area

Write $r=(x,y,z)^T$ with $r^Tr=1$. The polar angle $\theta\in[0,\pi]$ starts at $+z$. Azimuth $\phi\in[0,2\pi)$ runs from $+x$ toward $+y$. The horizontal radius is $\sin\theta$, so projection and inversion give

$$
r=(\sin\theta\cos\phi,\ \sin\theta\sin\phi,\ \cos\theta)^T. \tag{5}
$$

For a unit vector, $\theta=\arccos z$ and $\phi=\mathrm{atan2}(y,x)\ \mathrm{mod}\ 2\pi$. At either pole all azimuths denote the same point. The tangents in $\theta$ and $\phi$ are perpendicular with lengths one and $\sin\theta$. Their area element, with $u=\cos\theta$, is

$$
d\Omega=\sin\theta\,d\theta\,d\phi=|du|\,d\phi,\qquad \int_{S^2}d\Omega=4\pi. \tag{6}
$$

Each sample draws $u$ uniformly on $[-1,1]$ and $\phi$ independently and uniformly on $[0,2\pi)$. Sampling polar angles uniformly would overrepresent the small polar caps. Throughout, $\mathbb{E}$ denotes integration with probability measure $d\Omega/(4\pi)$.

### 3.2 A real basis for direction-dependent functions

Spherical harmonics are surface Laplacian eigenfunctions with eigenvalue $-\ell(\ell+1)$. Like Fourier modes on a circle, they form an orthonormal basis for square-integrable functions. Degree $\ell$ controls angular scale and has $2\ell+1$ orders from $-\ell$ to $\ell$. Our real convention takes sine for negative orders and cosine for positive orders. Signs and ordering vary between conventions [3].

Let $k=\sqrt{15/(4\pi)}$. In increasing signed order, our nine area-normalized modes are

$$
Y_{00}=\frac{1}{\sqrt{4\pi}},\qquad (Y_{1,-1},Y_{10},Y_{11})=\sqrt{\frac{3}{4\pi}}\,(y,z,x).
$$

$$
(Y_{2,-2},Y_{2,-1},Y_{20},Y_{21},Y_{22})=k\left(xy,yz,\frac{3z^2-1}{2\sqrt{3}},xz,\frac{x^2-y^2}{2}\right). \tag{7}
$$

Surface orthogonality gives $\int Y_{\ell m}Y_{jn}\,d\Omega=\delta_{\ell j}\delta_{mn}$. Each mode is a homogeneous harmonic polynomial restricted to the sphere, so $Y_{\ell m}(-r)=(-1)^\ell Y_{\ell m}(r)$. In particular, the five degree-two modes are even and have zero surface mean.

### 3.3 Three targets in the original units

We write each as $g(r)=r^TQr$ with symmetric $Q$. Its homogeneous polynomial has Laplacian $2\,\mathrm{tr}(Q)$, so trace zero selects pure degree two. Its range is given by the extreme eigenvalues.

| Task | Target in increasing order of m | Range |
| --- | --- | ---: |
| A · Zonal | $(3z^2-1)/2=\sqrt{4\pi/5}\,Y_{20}$ | [−0.5, 1] |
| B · Non-zonal | $x^2-y^2=\sqrt{16\pi/15}\,Y_{22}$ | [−1, 1] |
| C · Mixed | $\sum_{m=-2}^{2}c_mY_{2m}$ | [−0.693632, 0.551797] |

*Table 1. Generator definitions. C uses c = (0.6, −0.4, 0.7, 0.5, −0.3). The displayed bounds are analytical, rounded for C. No data-dependent scaling was applied.*

<!-- page -->

## 4. Quantum encoding and expressivity

### 4.1 One direction as a Bloch state

Starting from $|0\rangle$, apply $R_Y(\theta)$ and then $R_Z(\phi)$. The first operation creates real amplitudes and the second multiplies them by opposite half phases. Thus

$$
R_Z(\phi)R_Y(\theta)|0\rangle=e^{-i\phi/2}\left(\cos(\theta/2)|0\rangle+e^{i\phi}\sin(\theta/2)|1\rangle\right). \tag{8}
$$

The leading phase cancels in an expectation. Using the amplitudes inside the parentheses, $2\alpha^*\beta=\sin\theta\,e^{i\phi}$ gives $x$ and $y$ as its real and imaginary parts. The probability difference is $\cos\theta=z$. These are precisely the expectations of $X,Y,Z$. With $\sigma=(X,Y,Z)$ the outer product is

$$
\rho(r)=|\psi\rangle\langle\psi|=(I+xX+yY+zZ)/2. \tag{9}
$$

As a numerical check, the saved preparation of $(2,-3,6)/7$ gave Pauli means approximately $(0.285714,-0.428571,0.857143)$. The negative second component tests the sign of the relative phase, which computational-basis probabilities alone cannot reveal.

### 4.2 A population constraint at every depth

Encode once and hold the trained circuit fixed across all inputs. With a linear expectation readout, trace cyclicity yields $f=\mathrm{tr}(U^\dagger O U\rho)$. The Pauli basis spans the Hermitian two-by-two matrices, so $U^\dagger O U=aI+b\cdot\sigma$. Trace orthogonality gives $f=a+b\cdot r$. Only degrees zero and one occur. Composing input-independent layers changes the effective observable but cannot add degrees.

For a single Pauli observable, trace invariance forces $a=0$. Squaring the conjugated Pauli gives $I$, hence $\|b\|=1$. The product of this prediction with an even target integrates to zero by parity. Isotropy gives $\mathbb{E}[rr^T]=I/3$ since the trace is one. Writing $G=\mathbb{E}[g^2]=\|c\|^2/(4\pi)$ for the target's degree-two coefficient vector, we obtain

$$
\mathbb{E}[(b\cdot r-g)^2]=1/3+G. \tag{10}
$$

The zero predictor scores $G$. A learned gain could suppress the unwanted dipole. Nonlinear readouts and later data-dependent gates can introduce new frequencies and fall outside this proof.

### 4.3 Repeating a preparation

For $N$ wires we independently prepare the known angles on each. This uses classical information and requires no cloning of an unknown state. Expanding $\rho^{\otimes N}$ gives Pauli strings with coefficients proportional to products of $N$ factors from $\{1,x,y,z\}$. Contracting with any fixed observable after any fixed unitary yields a polynomial of degree at most $N$.

Removing traces decomposes a homogeneous polynomial of degree $j$ into harmonic parts of degrees $j,j-2,\ldots$ multiplied by powers of $r^Tr=1$. Thus $\ell_{\max}\leq N$. This ceiling does not imply complete access to the highest degree.

For example, consider an effective observable $X\otimes Y\otimes I$. Since the input is a product of copies, the expectation factorizes as $xy$. Replacing $Y$ by $I$ leaves just $x$. Changing only the observable changes the degree. Section 8 tests the corresponding predictions with Pauli strings of different lengths.

<!-- page -->

### 4.4 Which quadratics can one CNOT produce?

Consider exactly two identical copies, independent local rotations $V_0,V_1$, one CNOT $C$ from wire 0 to wire 1, then target $Z$. The output bit parity gives $C^\dagger(I\otimes Z)C=Z\otimes Z$. Write the conjugated local observables as $a\cdot\sigma$ and $b\cdot\sigma$ for unit vectors $a,b$. Factorization of the initial state gives

$$
f=(a\cdot r)(b\cdot r)=r^TSr,\qquad S=(ab^T+ba^T)/2. \tag{11}
$$

Put $t=a\cdot b$. Acting on $a+b$ and $a-b$ gives eigenvalues $(t+1)/2$ and $(t-1)/2$. The perpendicular direction has eigenvalue zero, with the rank-one cases obtained by continuity. Consequently $\mathrm{tr}(S)=t$ and $\mathrm{tr}(S^2)=(1+t^2)/2$. A constant component $t/3$ can accompany the quadratic harmonic.

The eigenvalue gap between the largest and smallest eigenvalues is always one. A traceless target would require $t=0$ for exact representation. The only possible nonzero eigenvalues would then be $1/2$ and $-1/2$. On the sphere equality of two homogeneous quadratic forms implies equality everywhere by radial scaling. A different target spectrum therefore rules out an exact fit.

### 4.5 An attainable population minimum

Rotational invariance and index symmetry make the fourth moment proportional to the sum of the three pairwise contractions. Equivalently $\mathbb{E}[(u\cdot r)^4]$ is proportional to $\|u\|^4$ for every vector $u$. Setting $i=j$ and $k=l$ and summing gives $1=\mathbb{E}[(r^Tr)^2]$ on the left and $9+3+3$ copies of the constant on the right. Hence

$$
\mathbb{E}[r_i r_j r_k r_l]=(\delta_{ij}\delta_{kl}+\delta_{ik}\delta_{jl}+\delta_{il}\delta_{jk})/15. \tag{12}
$$

Contracting with $D_{ij}D_{kl}$ for symmetric $D=S-Q$ gives the population MSE $\mathcal{E}=\mathbb{E}[(r^TDr)^2]$

$$
\mathcal{E}=\frac{(\mathrm{tr}D)^2+2\,\mathrm{tr}(D^2)}{15}=G+\frac{1+2t^2-4\,\mathrm{tr}(SQ)}{15}. \tag{13}
$$

Let $h,l$ be the largest and smallest eigenvalues of $Q$. For fixed $t$ the positive eigenvalue of $S$ should multiply the largest Rayleigh quotient of $Q$ and the negative one the smallest. Orthogonal extreme eigenvectors $u_h,u_l$ attain both simultaneously. Thus $15(\mathcal{E}-G)=1+2t^2-2(h-l)-2t(h+l)$ at optimal orientation. Its derivative is $4t-2(h+l)$, so

$$
t_*=\mathrm{clip}((h+l)/2,-1,1),\qquad a,b=\sqrt{(1+t_*)/2}\,u_h\ \pm\sqrt{(1-t_*)/2}\,u_l. \tag{14}
$$

These directions are realizable. Local gates $R_X(\alpha),R_Y(\beta),R_Z(\gamma)$ in time order produce effective axis $(-\sin\beta,\cos\beta\sin\alpha,\cos\beta\cos\alpha)$, covering the sphere. The last rotation commutes with $Z$.

### Constructive solutions for the three tasks

For A, $Q=\mathrm{diag}(-1/2,-1/2,1)$ and one optimum is $(5z^2-3x^2)/8$. For B, $Q=\mathrm{diag}(1,-1,0)$ gives $(x^2-y^2)/2$.

For C, split each cross coefficient equally between its two matrix entries. Equation (14) gives $t_*=-0.070917$ and axes approximately $(0.7221,-0.5384,0.4344)$ and $(-0.4567,0.2155,0.8631)$. These axes specify a complete optimal predictor through (11). For B the optimum at $t=0$ matches the target axes at half amplitude. The residual $-g_B/2$ gives minimum MSE $\mathbb{E}[g_B^2]/4=1/15$. Section 8 compares all three controls with training.

<!-- page -->

### 4.6 Separate spherical angles

The comparison circuit applies $R_Y(\theta)$ to one wire and $R_Y(\phi)$ to the other. Their Bloch vectors have the form $(\sin u,0,\cos u)$. Retaining the local rotations, CNOT and target $Z$ of Section 4.4 gives

$$
f_{\mathrm{ang}}=(a_x\sin\theta+a_z\cos\theta)(b_x\sin\phi+b_z\cos\phi). \tag{15}
$$

Only first azimuthal frequency survives. Integration in $\phi$ gives zero overlap with A (order zero) and B (order two). On either target the population loss is therefore $G+\mathbb{E}[f_{\mathrm{ang}}^2]$. Choosing a local axis along $y$ realizes zero. C contains $yz$ and $xz$ terms, so overlap is possible. The separate encoding also retains an arbitrary azimuth at a pole, where the second wire alone gives $\cos\phi$. The poles have zero area. The frequency restriction explains the population mismatch.

## 5. Implementation methodology

### 5.1 From a direction to an update

PennyLane supplies elementary gates, circuit recording, state-vector simulation on `default.qubit` and measurements [4, 5]. The project constructs each encoder and variational layer explicitly. NumPy supplies the numerical operations for sampling, harmonic projection, differentiation, losses and optimization. The production learning path uses no automatic differentiation or prebuilt variational template. Each parameter tensor indexes the layer, wire and rotation slot in that order. The Jacobian flattens these axes in row-major order.

```mermaid
flowchart LR
    A[Direction] --> B[Encode angles]
    B --> C[Variational gates]
    C --> D[Pauli outputs]
    D --> E[Readout and MSE]
    Y[Label] --> E
    C --> F[Shift Jacobian]
    E --> G[Chain rule]
    F --> G
    G --> H[Batch mean]
    H --> I[Adam update]
    I --> C
```

*Figure 2. Learning path. The label enters the loss only. Pair and Angles include a CNOT. Gates are re-evaluated at shifted angles with the same inputs. One optimizer step follows the entire batch. Fixed features skip the quantum derivative.*

### 5.2 Sharing the training machinery

`QNNRegressor` wraps the circuit. `LinearReadoutRegressor` packs the quantum angles, ordered weights and intercept into one vector. For measurement vector $v$, affine prediction $f=q^Tv+b$ and sample derivative $\delta=2(f-g)$, the gradients before averaging are

$$
\nabla_q L_i=\delta v,\qquad \partial_b L_i=\delta,\qquad \nabla_w L_i=J^T(\delta q). \tag{16}
$$

`Trainer` evaluates every gradient at the same parameters before averaging. It supports gradient descent, momentum and Adam. Adam averages gradients and their elementwise squares with exponential decays, corrects both moments for zero initialization, and divides the corrected first moment by the square root of the corrected second plus a stabilizer. The trainer restores parameters and optimizer state from the selected epoch.

<!-- page -->

## 6. Experimental methodology

### 6.1 Matched comparisons

The main experiment (M8) crossed three targets, five models and seeds 7, 19 and 42. For seed $s$, we drew 80 area-uniform directions, reused the same permutation split across models and targets, and assigned 56 to training, 12 to validation and 12 to test. Split, shuffle and initialization seeds were $s+1,s+2,s+3$. Angles remained in radians and targets retained their original scales.

| Model | Preparation | Wires | Measurement | Q / C | Gates | Depth |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single | Bloch | 1 | Local Z | 3 / 0 | 5 | 5 |
| Pair | Bloch × 2 | 2 | CNOT → target Z | 6 / 0 | 11 | 6 |
| Angles | Separate RY | 2 | CNOT → target Z | 6 / 0 | 9 | 5 |
| Joint | Bloch × 2 | 2 | 9 products + affine | 6 / 10 | 10 | 5 |
| Fixed | Bloch × 2 | 2 | 9 products + affine | 0 / 10 | 4 | 2 |

*Table 2. Main architectures. Q and C count trainable quantum angles and classical scalars. Gate counts include encoding. Depth counts sequential stages with disjoint gates parallelized. Fixed trains only its affine readout.*

Single, Pair and Angles read one expectation directly. Pair and Angles share initial parameters and the same CNOT direction. Joint applies independent local rotations without a CNOT. Fixed measures the unrotated copies. The last two read XX, YY, ZZ, XY, XZ, YZ, YX, ZX and ZY in wire order 0 then 1. Their nine weights and bias allow predictions outside $[-1,1]$.

### 6.2 Training and selection

Trainable wires used one layer of independent X, Y and Z rotations in that order, initialized from a zero-mean normal distribution with standard deviation 0.5 rad. Readout weights and bias started at zero. Each fit used parameter-shift, MSE and Adam with learning rate 0.05, decays 0.9 and 0.999, and stabilizer $10^{-8}$. Fifteen epochs of seven shuffled batches of eight gave 105 updates, without clipping or early stopping.

We selected the first minimum validation MSE including epoch zero. Training and validation metrics used the full respective splits at each epoch boundary. Test and grid evaluations followed selection. Each configuration records its indices, initialization, history and resource counts. Versioned NPZ checkpoints hold JSON metadata and numeric arrays with pickling disabled. All 45 restored models reproduced the saved test predictions.

The follow-up (M9) reused six one-layer zonal runs and added 12 fits at depths two and three plus nine one-layer initialization fits. It retained the splits, optimizer and epoch budget. Fixed measurement controls and training-only least squares used no additional variational fitting.

### 6.3 Two evaluation populations

Test RMSE is the square root of mean squared residual on 12 unseen directions. Test $R^2=1-\sum_i(f_i-g_i)^2/\sum_i(g_i-\bar g)^2$ uses that split's mean. Negative scores indicate greater squared error than this comparator. To estimate uniform population error, combine 24 Gauss–Legendre nodes in $z$ with 48 periodic azimuths. For area weights $w_i$ summing to $4\pi$,

$$
\widehat{\mathcal{E}}=\frac{\sum_i w_i(f_i-g_i)^2}{4\pi},\qquad \hat c_{\ell m}=\sum_i w_i f_i Y_{\ell m}(r_i). \tag{17}
$$

<!-- page -->

## 7. Experimental results

### 7.1 Prediction across 45 selected fits

Each entry is the mean and descriptive standard deviation across three seeds, with divisor three. We computed RMSE before averaging and retained negative $R^2$. The grid measures the whole sphere, while the test split can miss a region of high error. “Pair” below is “Two copies” in the figures.

| Task | Model | Test RMSE | Test R² | Sphere MSE |
| --- | ---: | ---: | ---: | ---: |
| A | Single | 0.74366 ± 0.14 | −1.97774 ± 1.01 | 0.53333 ± 0 |
| A | Pair | 0.22792 ± 0.0119 | 0.721456 ± 0.0689 | 0.060248 ± 0.00129 |
| A | Angles | 0.50789 ± 0.0668 | −0.332261 ± 0.146 | 0.23055 ± 0.025 |
| A | Joint | 0.0034699 ± 0.00108 | 0.999934 ± 3.49e−5 | 2.0414e−5 ± 1.13e−5 |
| A | Fixed | 0.0024542 ± 0.000804 | 0.999965 ± 2.35e−5 | 5.8173e−6 ± 4.01e−6 |
| B | Single | 0.74402 ± 0.0445 | −1.55462 ± 0.335 | 0.6 ± 0 |
| B | Pair | 0.24055 ± 0.0255 | 0.737303 ± 0.0054 | 0.067695 ± 0.00101 |
| B | Angles | 0.48209 ± 0.0503 | −0.0569967 ± 0.0684 | 0.26797 ± 0.0013 |
| B | Joint | 0.0028253 ± 0.00145 | 0.999951 ± 4.7e−5 | 9.4115e−6 ± 8.31e−6 |
| B | Fixed | 0.002912 ± 0.000352 | 0.999961 ± 7.9e−6 | 8.34e−6 ± 2.66e−6 |
| C | Single | 0.66002 ± 0.164 | −5.10429 ± 4.19 | 0.44076 ± 0 |
| C | Pair | 0.094168 ± 0.0077 | 0.895869 ± 0.0314 | 0.0088817 ± 0.00131 |
| C | Angles | 0.27486 ± 0.0528 | 0.1652 ± 0.152 | 0.091525 ± 0.005 |
| C | Joint | 0.0018811 ± 0.000295 | 0.99996 ± 9.58e−6 | 3.9772e−6 ± 7.25e−7 |
| C | Fixed | 0.0020899 ± 0.000246 | 0.999949 ± 1.54e−5 | 4.2384e−6 ± 9e−7 |

*Table 3. Held-out regression scores and quadrature MSE. A, B and C refer to Table 1. SDs below $10^{-12}$ appear as zero. Scientific notation uses powers of ten. All fits completed.*

![Per-seed held-out RMSE](../artifacts/m8/standard/rmse.png)

*Figure 3. Held-out RMSE by task. Dots show the three seeds. Black marks show the mean and one SD. The scale is logarithmic above 0.001. Lower values are better.*

Pair improved on Angles in all nine matched grid comparisons. The mean reductions in sphere MSE for A, B and C were 0.17031, 0.20027 and 0.08264. Angles had negative mean test $R^2$ on both targets with no first-order azimuthal component. Joint and Fixed achieved much lower errors, but both also used an expanded measurement set and ten classical parameters.

The difference between test and grid risk is visible even when the latter is known exactly. For Single on C the mean test MSE was 0.46256, compared with 0.44076 over the sphere. Squaring the mean test RMSE would give a different value because the square root was taken within each seed.

<!-- page -->

### 7.2 Spatial predictions and residuals

![Selected models on the sphere](../artifacts/m8/standard/surfaces.png)

*Figure 4. Seed 7, chosen in advance for visualization. Rows show A, B and C. Each target and its five validation-selected predictions use one signed scale and the same orthographic view, with north up.*

Single produces a tilted dipole in every row. Pair recovers the alternating signs of B but attenuates the lobes, consistent with the half-amplitude optimum. Joint and Fixed follow the inclined axes of C. The maps show one hemisphere, so the integrated errors in Table 3 remain essential.

![Absolute residuals on the sphere](../artifacts/m8/standard/errors.png)

*Figure 5. Absolute errors for the same seed and orientation. A shared power scale with exponent 0.4 makes small deviations visible. Light regions mark larger errors. Both figures interpolate a 41 by 80 display grid, independent of the scoring grid.*

Broad error bands remain for Single on A. The dark rightmost columns motivate a paired numerical comparison because the color resolution hides small deviations.

<!-- page -->

### 7.3 Learning curves

![Training and validation histories](../artifacts/m8/standard/loss.png)

*Figure 6. Training (teal) and validation (orange) MSE for all three seeds on a common logarithmic scale. Rows follow A, B and C. Both affine readouts reduce error by orders of magnitude. A drop in Single’s sample loss leaves its population error unchanged. For example, zonal seed 42 improved validation MSE from 0.26202 to 0.22749 while retaining sphere MSE 0.53333.*

<!-- page -->

### 7.4 A spectral check on the fit

![Signed harmonic coefficients](../artifacts/m8/standard/coefficients.png)

*Figure 7. Signed coefficients in increasing degree and order. Black denotes the target. Bars give seed means with SD. Pair captures the sign of B’s dominant mode but loses amplitude. For C, the mean Euclidean distance between the five learned and target coefficients was 0.275 for Pair and 0.00606 for Joint.*

![Power by degree](../artifacts/m8/standard/power.png)

*Figure 8. Power $P_\ell=\sum_m\hat c_{\ell m}^2$ is computed for each fit before averaging. Single concentrates $4\pi/3$ in degree one. Joint and Fixed recover the target degree-two power closely. Equal power alone cannot establish equal orientation.*

<!-- page -->

## 8. Expressivity and trainability analysis

### 8.1 Separating the approximation floor from excess error

Equation (10) predicts identical Single risk for every axis. The best Pair predictor in (14) has positive error on all three targets. The constructed gates matched their analytical predictions within $1.12\times10^{-15}$ on the grid. These are controls computed from the target, separate from learned angles.

| Task | Zero | Single | Pair floor | Pair fit | Excess |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 0.2000000 | 0.5333333 | 0.0583333 | 0.0602483 | 0.0019150 |
| B | 0.2666667 | 0.6000000 | 0.0666667 | 0.0676952 | 0.0010286 |
| C | 0.1074296 | 0.4407629 | 0.0073685 | 0.0088817 | 0.0015132 |

*Table 4. Uniform population MSE. Zero denotes the zero prediction. Single theory and observed means coincide at the precision shown. Pair excess subtracts the analytical minimum from the selected mean grid error before rounding.*

On A and B the constrained quadratic accounts for most of Pair’s error. On C the smaller floor makes the excess relatively more important. This difference can include finite training data, initialization, optimization and validation selection. Calling it entirely an optimizer failure would require further controls.

### 8.2 What changed with more layers?

![Depth comparison](../artifacts/m9/standard/depth.png)

*Figure 9. Zonal fits at one, two and three variational layers. Points show individual seeds at matched update counts. The right panel compares integrated quadratic power with the target.*

| Model | Layers | Angles | Test RMSE | Sphere MSE | Rows | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single | 1 | 3 | 0.74366 | 0.533333 | 5,880 | 0.612 |
| Single | 2 | 6 | 0.83052 | 0.533333 | 10,920 | 1.128 |
| Single | 3 | 9 | 0.86112 | 0.533333 | 15,960 | 1.807 |
| Pair | 1 | 6 | 0.22792 | 0.060248 | 10,920 | 1.679 |
| Pair | 2 | 12 | 0.24386 | 0.063432 | 21,000 | 3.596 |
| Pair | 3 | 18 | 0.24294 | 0.062275 | 31,080 | 6.688 |

*Table 5. Three-seed zonal means. Rows count logical circuit inputs used for updates per fit. Seconds include epoch scoring. The one-layer rows reuse the original fits.*

Single stays at $8/15$ at every depth by (10). For Pair, two CNOTs with zero rotations cancel, exposing a linear term. Mean degree-one power reached 0.01896 and 0.00816 at depths two and three. Equation (14) no longer bounds this changed family. Depth three beat depth one only on seed 19 and cost 2.85 times as many rows.

<!-- page -->

### 8.3 Which copies enter the measurement?

![Copy and observable controls](../artifacts/m9/standard/measurements.png)

*Figure 10. Fixed preparations. Bars partition integrated squared amplitude by degree through two, with the remaining energy in red. I denotes an unmeasured wire. CNOT uses two copies and no effective local rotations.*

Product expectations factorize. One copy gives $z$ under $Z$, two give $z^2$ under $ZZ$, and three give $z^2$ under $ZIZ$. CNOT control and target readouts recover $z$ and $z^2$ respectively. All seven measured functions agreed with these monomials within $7.78\times10^{-16}$. For three measured copies,

$$
z^3=\frac{3}{5}z+\frac{2}{5}P_3^{\mathrm{Leg}}(z),\qquad P_3^{\mathrm{Leg}}(z)=(5z^3-3z)/2. \tag{18}
$$

The cubic is odd, with no degree-two term. The residual energy after degree two was 0.287231, matching $(2/5)^2(4\pi/7)=16\pi/175$. The degree-three identification follows from the Legendre identity. The numerical projection stops at degree two.

### 8.4 A symmetry trap at initialization

| Start | Initial norm | Last val. MSE | Test RMSE | Sphere MSE ± SD |
| --- | ---: | ---: | ---: | ---: |
| Zero | 0.03705 | 0.13702 | 0.34149 | 0.13660 ± 0.00347 |
| Small normal | 0.03526 | 0.06290 | 0.23944 | 0.06228 ± 0.00372 |
| Uniform | 0.21317 | 0.07494 | 0.23825 | 0.06155 ± 0.00209 |

*Table 6. One-layer zonal Pair. Means over three seeds. The initial norm measures the whole training gradient before the first step. The last validation MSE is at epoch 15. Test and sphere scores use validation selection.*

At identical wire angles the prediction is symmetric under wire exchange, so corresponding partial derivatives agree on every minibatch. Adam starts with equal moments and preserves the equality in exact arithmetic. At zero, each X-rotation derivative of the prediction is $yz$ and each Y-rotation derivative is $-xz$. A finite split can give a nonzero loss gradient without breaking the equality. Final Z rotations commute with the readout.

Tied axes yield $(a\cdot r)^2$, always nonnegative despite A’s negative equatorial belt. The best tied prediction is $z^2$, with risk $\mathbb{E}[(1-z^2)^2]/4=2/15$. The observed 0.13660 lies near that value. Independent Gaussian offsets of SD 0.01 rad broke the symmetry and reduced mean risk to 0.06228 despite a similar initial gradient norm. Uniform starts used $[-\pi,\pi)$. These observations concern gradient direction as well as size.

<!-- page -->

### 8.5 Why fixed quantum features were sufficient

Two unentangled copies give $V_{ij}=\langle\sigma_i\otimes\sigma_j\rangle=r_i r_j$. The nine products contain six distinct symmetric monomials. Since $\mathrm{tr}(rr^T)=1$, their span consists of one constant and five traceless quadratics. A bias is redundant. In particular, $(3V_{zz}-1)/2$, $V_{xx}-V_{yy}$ and $\mathrm{tr}(Q_C^T V)$ construct A, B and C without training.

Independent local rotations transform $V$ into $R_0 V R_1^T$. With unrestricted weights $W$,

$$
\mathrm{tr}(W^T R_0 V R_1^T)=\mathrm{tr}[(R_0^T W R_1)^T V]. \tag{19}
$$

This invertible change of weights leaves the function space unchanged. Feature matrices for the unrotated frame, two prescribed rotations and nine trained frames all had rank six with or without bias. Redundant parameters can still alter the optimization path. Joint beat Fixed on five of nine paired test MSEs and four of nine grid MSEs. Neither criterion gives a stable winner.

### 8.6 A classical solution in the known basis

Construct the five degree-two columns $H_{im}=Y_{2m}(r_i)$ from Cartesian training rows. Solve $\min_c\|Hc-g\|^2$ by least squares using only those 56 rows. All nine designs had rank five. Since the noiseless labels lie in the column space, the coefficient vector is unique and the exact residual is zero in real arithmetic.

| Task | Fixed | Joint | Least squares |
| --- | ---: | ---: | ---: |
| A · Zonal | 5.817e−6 | 2.041e−5 | 1.511e−31 |
| B · Non-zonal | 8.340e−6 | 9.411e−6 | 5.644e−31 |
| C · Mixed | 4.238e−6 | 3.977e−6 | 3.181e−31 |

*Table 7. Mean sphere MSE by readout. Least squares uses the known harmonic family and learns its coefficients. Its errors reflect floating-point roundoff. It uses no quantum evaluations.*

### 8.7 Computational cost

The experiments ran sequentially using exact simulation on an Intel Core i5-1235U. One training batch costs $B(1+2p)$ logical rows for $p$ quantum angles. A single backend call can broadcast multiple rows and return multiple observables per row. These counts give different views of work and cannot be equated to hardware shots.

| Study | Logical rows | Calls | Expectations | Fit seconds |
| --- | ---: | ---: | ---: | ---: |
| M8 · 45 fits | 547,872 | 46,014 | 1,878,048 | 83.49 |
| M8 · reference | 1,152 | 1 | 10,368 | — |
| M9 · 21 new fits | 430,044 | 43,087 | 544,092 | 53.80 |

*Table 8. Recorded costs. Fit times sum over runs and include epoch metrics. Other counts include scoring. M8 controls are itemized separately. M9 includes diagnostics and fixed controls but excludes reused training.*

The M8 updates alone consumed 355,320 logical rows across 4,725 steps. M9 added 335,160 update rows across 2,205 new steps. M9 also measured initial gradients on all 27 configurations, including the six reused fits. Table 8 includes those extra calls exactly once.

Joint and Fixed requested nine expectations per row. Joint used 10,920 update rows per fit versus 840 for Fixed. Their respective mean fit times were 5.093 and 0.477 seconds. These CPU measurements include simulator overhead. On hardware, incompatible observables may also require separate settings.

<!-- page -->

## 9. Discussion and limitations

### 9.1 Reading the evidence against the hypotheses

The experiments support three predictions about encoding and measurement. First, Single cannot fit any nonzero pure degree-two target under its stated assumptions. Six of nine fits selected the initial parameters. Even a better validation epoch in the other runs could only change the orientation of a dipole. Second, Pair gained useful quadratic components and beat both Single and the zero predictor on all nine grid comparisons. Third, the matched Angles circuit generated a different family whose first azimuthal frequency prevented overlap with A and B.

The spectral evidence distinguishes an exact obstruction from a numerical one. The nine-mode Gram matrix on the original 6 by 12 quadrature grid differed from identity by at most $8.89\times10^{-16}$ entrywise. In the main comparison, integrated residual energy beyond degree two for the Bloch models stayed below $7\times10^{-29}$. For Angles it ranged from about 0.000139 to 0.128704. Doubling the grid dimensions to 48 by 96 changed its MSE by at most $1.17\times10^{-5}$ across runs. This empirical convergence check supplies no universal error bound.

### 9.2 What the comparison cannot decide

A richer readout clearly helped on these tasks. The evidence does not support a consistent gain from training the local frames once all nine products are available. The ability to optimize every representable function remains inconclusive. Both expressive readouts trained well at the standard budget. Zero initialization provides a specific counterexample to assuming that an optimizer can always reach the full family optimum.

The depth study gives no evidence of a consistent improvement with added layers at 105 updates. Its longer circuits consumed more computation. It leaves open both the optimal deeper error and the effect of allowing more updates. Small local gradients in two-qubit models cannot establish an exponential decay of gradient variance with system size or a barren plateau.

### 9.3 Limits of generalization

Twelve test points per fit can give unstable rankings. Across three seeds, samples, splits, shuffling and initial angles changed together. The reported deviations are descriptive. The tasks share the same points within a seed, so the nine task–seed pairs do not constitute nine independent datasets. No significance claim follows.

The noiseless simulator and synthetic targets omit measurement uncertainty and uneven sampling. The classical solver knows the correct basis, and the affine models have additional measurements and coefficients. Comparing these approaches exposes the value of prior knowledge. A claim of computational advantage would require broader tasks, scaling evidence, strong classical alternatives and matched resource budgets.

## 10. Conclusion

Encoding sets the possible harmonic degrees. The ansatz and measured observables determine which combinations survive. Optimization then selects among the functions reachable from its initial conditions. A second Bloch copy was useful here because its measured products matched the target symmetry. Once the complete quadratic feature space was available, additional quantum angles brought no consistent gain. A direct classical fit solved these known-basis tasks to numerical precision.

<!-- page -->

## References

[1] Maria Schuld, Ryan Sweke and Johannes Jakob Meyer (2021). [Effect of data encoding on the expressive power of variational quantum-machine-learning models](https://doi.org/10.1103/PhysRevA.103.032430). Physical Review A 103, 032430. Preprint arXiv:2008.08605.

[2] Maria Schuld, Ville Bergholm, Christian Gogolin, Josh Izaac and Nathan Killoran (2019). [Evaluating analytic gradients on quantum hardware](https://doi.org/10.1103/PhysRevA.99.032331). Physical Review A 99, 032331.

[3] T. Mark Dunster. [Spherical and Spheroidal Harmonics](https://dlmf.nist.gov/14.30), Section 14.30 of Legendre and Related Functions. NIST Digital Library of Mathematical Functions. Section 3 above specifies the real basis used here.

[4] PennyLane. [DefaultQubit](https://docs.pennylane.ai/en/stable/code/api/pennylane.devices.default_qubit.DefaultQubit.html). PennyLane API documentation, version 0.45.1.

[5] Josh Izaac (2019). [Basic tutorial: qubit rotation](https://pennylane.ai/demos/tutorial_qubit_rotation). PennyLane Demos, updated 17 April 2026.

[6] Maria Schuld and Johannes Jakob Meyer (2020). [Quantum models as Fourier series](https://pennylane.ai/demos/tutorial_expressivity_fourier_series). PennyLane Demos, updated 16 June 2026.

## Appendix A. Reproduction and evidence

### A.1 Reproduce in a fresh checkout

Use Python 3.12 and uv at the repository root. Provision the locked environment before going offline. Run in a clean artifact directory so that existing M7 figures and M8 records are preserved.

```sh
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
uv run python examples/m7_spherical_encoding.py
uv run python examples/m8_spherical_learning.py --mode standard
uv run python examples/m9_expressivity_analysis.py --mode standard
git diff --check
```

For a quick execution check use `--mode smoke` for both M8 and M9. The report uses standard results exclusively. The M9 driver consumes the matching M8 archive, including the Joint checkpoints. A new fit creates a fresh shuffle stream. Exact interruption and resumption were outside the study.

### A.2 Audit trail

The full seed tables are in [M8-results.md](../docs/milestones/M8-results.md) and [M9-results.md](../docs/milestones/M9-results.md) under `docs/milestones/`. M8 stores the frozen protocol, indices, histories, predictions and selected checkpoints under `artifacts/m8/standard/`. M9 stores its configuration, controls, classical fits and summary under `artifacts/m9/standard/`. Both include timing and evaluation counts. Wall times depend on system load.

Independent verification reconstructed the 66 distinct selected circuits from their parameter arrays using explicit unitary matrices. Held-out and grid errors, harmonic coefficients and powers agreed with the archived metrics within $2\times10^{-12}$. The six reused depth-one records were checked against their originals.

Git ignores generated artifacts. Preserve these directories and `artifacts/m7/` with the project for offline access to original arrays and Markdown figures. Regeneration produces new timings. The PDF embeds every figure and can be read independently.
