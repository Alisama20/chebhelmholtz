# Method

## Weak form

The equation in a box $`\Omega`$ is

```math
-\nabla^2 u + s\,u = f,
```

and each side has one of these conditions, with $`n`$ outwards:

- $`u = g`$ (`"dirichlet"`),
- $`\partial u/\partial n = g`$ (`"neumann"`),
- $`\partial u/\partial n + h\,u = g`$ (`Robin(h)`).

Multiply by a function $`v`$ that is zero at the Dirichlet sides, and integrate by parts. With $`\Gamma`$ as the other sides, and $`h = 0`$ at the Neumann ones,

```math
\int_\Omega \nabla u\cdot\nabla v + s\int_\Omega u\,v + \int_\Gamma h\,u\,v = \int_\Omega f\,v + \int_\Gamma g\,v.
```

The conditions with a derivative are inside this equation, so the functions do not have to satisfy them one by one. The Dirichlet ones do. The library first takes a function with the values $`g`$ at the Dirichlet sides, interpolated linearly between opposite sides, and solves for the rest.

## Functions of one axis

With $`\xi`$ from -1 to 1 along the axis, the functions

```math
\phi_n(\xi) = T_{n+2}(\xi) - T_n(\xi)
```

vanish at both ends, because $`T_n(\pm 1) = (\pm 1)^n`$. They span all the polynomials up to a degree that do. An axis with a free end also needs $`1 + \xi`$ or $`1 - \xi`$, and one with two free ends needs 1 and $`\xi`$.

The matrices of an axis are

```math
M_{ij} = \int \phi_i\,\phi_j\,dx, \qquad K_{ij} = \int \phi_i'\,\phi_j'\,dx + \sum_{ends} h\,\phi_i\,\phi_j.
```

Their integrals have a closed form, from

```math
T_iT_j = \frac{T_{i+j} + T_{|i-j|}}{2}, \qquad \int_{-1}^{1} T_n\,d\xi = \frac{2}{1 - n^2} \quad (n\ \text{even}).
```

A periodic axis uses $`1, \cos k\theta, \sin k\theta`$ with $`\theta = 2\pi(x-a)/L`$. They are already the modes of the axis, with eigenvalues $`(2\pi k/L)^2`$.

## One axis at a time

In two dimensions, the matrix of all the unknowns is $`A = K_x\otimes M_y + M_x\otimes K_y + s\,M_x\otimes M_y`$. The first version of the code built it. With $`n`$ functions per axis that needs a memory of $`n^4`$ and a time of $`n^6`$.

Let the columns of $`V`$ be the solutions of the eigenvalue problem of one axis,

```math
K V = M V \Lambda, \qquad V^T M V = 1.
```

They are the modes of the axis, such as the harmonics of a string. In terms of the products of modes, $`A`$ is diagonal, with entries $`\lambda_i + \lambda_j + s`$ [1]. The solution is then

```math
U = V_x\,\frac{V_x^T\,F\,V_y}{\lambda_i + \lambda_j + s}\,V_y^T,
```

with $`F`$ as the integrals of the source times each function. It is the same in any number of dimensions, and $`s`$ is only in the division. If a divisor is zero, there is a solution only if the source does not excite that mode. This happens for a Neumann problem with $`s = 0`$.

## Coefficients that depend on the position

For $`-\nabla\cdot(a\,\nabla u) + c\,u = f`$ the integrals have the coefficients inside, and the modes of each axis do not make the matrix diagonal. The library never builds that matrix. It multiplies by it with the values at the Gauss points, one axis at a time, and uses the conjugate gradient method. Each iteration costs about the same as a few direct solves.

The direct solver is the preconditioner. The best sum $`v_1(x) + v_2(y)`$ replaces $`\bar a\,c/a`$, where $`\bar a`$ is the geometric mean of $`a`$, so each axis solves $`-\bar a\,\phi'' + v\,\phi = \lambda\phi`$. The change of variable $`\sqrt a\,u`$ takes out most of the effect of $`a`$ [3]:

```math
P^{-1} = \sqrt{\bar a/a}\;\bigl(-\bar a\nabla^2 + v_1 + v_2\bigr)^{-1}\sqrt{\bar a/a}
```

These are the iterations for a relative error of 1e-12 in a square, with $`a`$ smooth:

| Largest $`a`$ over the smallest | 10 | 100 |
|---|---|---|
| Degree 32 | 21 | 45 |
| Degree 64 | 26 | 66 |
| Degree 64, without a preconditioner | 3527 | more than 5000 |

The modes use the method LOBPCG [4]. It starts from the lowest modes of the operator between the first 300 products of modes of the axes. If the potential is a sum of one per axis, that is already the solution. For small problems, the library builds the matrix.

## Discs and cylinders

In a disc of radius 1, the polynomials of $`x`$ and $`y`$ up to a degree $`N`$ are the sums of the Zernike polynomials

```math
r^m\,P_k^{(0,m)}(2r^2 - 1)\,\cos m\theta, \qquad r^m\,P_k^{(0,m)}(2r^2 - 1)\,\sin m\theta, \qquad m + 2k \le N,
```

where $`P_k^{(0,m)}`$ are Jacobi polynomials [5]. They are smooth at the centre, and each $`m`$ is independent of the others:

```math
\int \nabla u\cdot\nabla v \;\to\; \int_0^1\Bigl(R'S' + \frac{m^2}{r^2}R\,S\Bigr)\,r\,dr.
```

So there is one small eigenvalue problem for each $`m`$. The differences of two consecutive $`k`$ are zero at the side. The square roots of the eigenvalues are the zeros of the Bessel function $`J_m`$.

The values at the side need no interpolation: $`r^m\cos m\theta`$ takes the value $`\cos m\theta`$ there, and its Laplacian is zero.

A cylinder is a disc times an axis, so its eigenvalues are the sums of the ones of both, as in a box.

## Heat in round bodies

`RoundBody` solves, with no changes around the axis,

```math
C\,\frac{\partial T}{\partial t} = \frac1r\frac{\partial}{\partial r}\Bigl(k_r\,r\,\frac{\partial T}{\partial r}\Bigr) + k_z\,\frac{\partial^2 T}{\partial z^2} + q,
```

where $`C`$, $`k_r`$ and $`k_z`$ are numbers in each layer. Each side loses $`h\,(T - T_{air})`$. If there is a resistance $`R`$ between two layers, the temperature jumps there, and the heat that crosses is the jump over $`R`$.

Along the radius, each layer has its own polynomials, and two layers share one function at the side between them. So the jump of a property costs no precision. Along the axis there are Legendre polynomials for the whole height. The weak form gives

```math
M\,\dot a = -K\,a + B\,u(t),
```

with $`u`$ as the power and the temperature of the air at each side. There are some 200 unknowns for one layer. The modes with $`Kv = \lambda Mv`$ make the equations independent, and if $`u`$ is a straight line between two times, each one has an exact solution:

```math
a_{n+1} = e^{-\lambda\tau}a_n + \tau\,\bigl[(\varphi_1 - \varphi_2)\,b_n + \varphi_2\,b_{n+1}\bigr], \qquad \varphi_1 = \frac{1 - e^{-x}}{x}, \quad \varphi_2 = \frac{x - 1 + e^{-x}}{x^2}, \quad x = \lambda\tau.
```

The only error is the one of the polynomials. It is largest just after a sudden change at a side, when a thin layer gets hot or cold. These are the errors for the can of the examples, which starts at 1 and has its sides at 0:

| Degrees along the radius and the axis | 12 and 12 | 20 and 20 | 30 and 30 |
|---|---|---|---|
| Largest error after 30 s | 7e-3 | 5e-4 | 4e-5 |
| After 10 minutes | 1e-4 | 2e-7 | 7e-8 |

## The heat from a thermometer

The temperature of the surface is a linear function of the power at each time before. `find_power` inverts it. The heat takes minutes to come out, so the surface hides the fast changes of the power, and many powers explain the same measurements. It needs one more rule: the power is a random walk,

```math
q_{j+1} = q_j + s\,\sqrt{t_{j+1} - t_j}\;\varepsilon_j, \qquad y_i = T_i(q) + \sigma\,\eta_i,
```

with $`\varepsilon`$ and $`\eta`$ as independent normal numbers. For given $`s`$ and $`\sigma`$, the most probable power and its errors come from linear algebra. And $`s`$ and $`\sigma`$ are the ones that make the measurements most probable, so there is nothing to choose by hand. With simulated measurements, the error that it gives is right within 2 %, and 96 % of the powers are within two errors.

### Limits

These errors only count the noise of the thermometer. In practice, other things matter more:

- **The cooling.** The core is hotter than the surface because heat goes out. Without the right cooling, the difference is wrong in the same proportion.
- **The thermometer.** One that is fixed to the surface from the outside also feels the air. I tried two tests of another laboratory with cells of 26 mm. Their papers do not give the cooling, so I took 10 W/(m² K), usual for still air. With a thermocouple on the surface [6] the core came out 4 °C too cold of 30. With an infrared camera [7] it was 2 °C of 40. I think that the contact of the thermocouple is the reason, but I cannot prove it.
- **The temperature of the air.** By default it is the first one that the thermometer measures, because a body rests there before a test.

## Precision at high degrees

The largest eigenvalues grow with the fourth power of the degree. A direct solution of $`Kv = \lambda Mv`$ has errors relative to the largest one, and the small ones lose digits. They are the ones that matter. The library solves for the inverses,

```math
M v = \mu\,K v, \qquad \mu = 1/\lambda,
```

where the small $`\lambda`$ are the largest $`\mu`$. If the axis has free ends, $`K`$ can have zero or negative eigenvalues, and $`K + \sigma M`$ takes its place with a $`\sigma`$ that makes it positive. This is the largest relative error of the first eigenvalues with two Dirichlet ends:

| Degree | 32 | 64 | 128 | 256 | 400 |
|---|---|---|---|---|---|
| $`Kv = \lambda Mv`$ | 2e-13 | 3e-12 | 9e-12 | 3e-10 | 4e-9 |
| $`Mv = \mu Kv`$ | 1e-15 | 1e-15 | 3e-15 | 2e-15 | 3e-15 |

The functions $`L_n - L_{n+2}`$ with Legendre polynomials are another way to keep the digits [2]. They span the same space.

## Choosing the degree

`tail` gives the size of the last coefficients of the solution. If it is above the error you need, use a higher degree. These are the degrees for an error of 1e-10:

| Waves across the box | 1 | 3 | 10 | 30 | 100 |
|---|---|---|---|---|---|
| Degree | 16 | 28 | 58 | 132 | 368 |

| Thickness of a layer at a side, over the size of the box | 0.1 | 0.01 | 0.001 | 0.0001 |
|---|---|---|---|---|
| Degree | 18 | 48 | 146 | 460 |

For many waves the limit is $`\pi`$ points per wave. Layers next to a side are cheap, because the points are closer there: the degree grows with the square root of the inverse of the thickness. A large $`s`$ gives layers of thickness $`1/\sqrt s`$.

## Corners

The error falls faster than any power if the solution is smooth, and at a corner that needs more than smooth data. With $`u = 0`$ at the sides, the equation at the corner says $`f = 0`$. If the source is not zero there, the solution has a term like $`r^2\log r`$. If the value jumps from one side to the next, the solution jumps too. These are the errors in a square:

| Degree | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|
| Source 1, zero at the sides, largest error | 4e-5 | 1e-6 | 7e-9 | 6e-11 | 7e-13 |
| One side at 1, zero at the others, away from the corners | 1e-3 | 2e-5 | 3e-6 | 2e-7 | 1e-8 |

In the second case the error next to the two corners does not get small.

## References

1. R. E. Lynch, J. R. Rice and D. H. Thomas, *Numer. Math.* **6**, 185 (1964). [doi:10.1007/BF01386067](https://doi.org/10.1007/BF01386067)
2. J. Shen, *SIAM J. Sci. Comput.* **15**, 1489 (1994). [doi:10.1137/0915089](https://doi.org/10.1137/0915089)
3. P. Concus and G. H. Golub, *SIAM J. Numer. Anal.* **10**, 1103 (1973). [doi:10.1137/0710092](https://doi.org/10.1137/0710092)
4. A. V. Knyazev, *SIAM J. Sci. Comput.* **23**, 517 (2001). [doi:10.1137/S1064827500366124](https://doi.org/10.1137/S1064827500366124)
5. G. M. Vasil, K. J. Burns, D. Lecoanet, S. Olver, B. P. Brown and J. S. Oishi, *J. Comput. Phys.* **325**, 53 (2016). [doi:10.1016/j.jcp.2016.08.013](https://doi.org/10.1016/j.jcp.2016.08.013)
6. S. J. Drake et al., *J. Power Sources* **285**, 266 (2015). [doi:10.1016/j.jpowsour.2015.03.008](https://doi.org/10.1016/j.jpowsour.2015.03.008)
7. D. Anthony et al., *Int. J. Heat Mass Transfer* **111**, 223 (2017). [doi:10.1016/j.ijheatmasstransfer.2017.03.095](https://doi.org/10.1016/j.ijheatmasstransfer.2017.03.095)
