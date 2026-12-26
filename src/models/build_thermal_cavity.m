function [H, A, Ls, gammas, Z0] = build_thermal_cavity(m, delta_c, omega, gamma_down, gamma_up, coherent_alpha)
%BUILD_THERMAL_CAVITY Driven-dissipative thermal bosonic cavity (tridiagonal, Hurwitz).
if nargin < 2, delta_c = 0.2; end
if nargin < 3, omega = 0.2; end
if nargin < 4, gamma_down = 5.0; end
if nargin < 5, gamma_up = 1.0; end
if nargin < 6, coherent_alpha = 2.0; end

n_diag = (0:m-1).';
sqrt_n = sqrt((1:m-1).');
a = spdiags([zeros(1, 1); sqrt_n], 1, m, m);
adag = a';
num_op = spdiags(n_diag, 0, m, m);
H = delta_c * num_op + omega * (a + adag);
Ls = {a, adag};
gammas = [gamma_down, gamma_up];

A = -1i * H;
for k = 1:numel(Ls)
    if gammas(k) > 0.0
        A = A - 0.5 * gammas(k) * (Ls{k}' * Ls{k});
    end
end

v = zeros(m, 1);
v(1) = 1.0;
for n = 2:m
    v(n) = v(n - 1) * coherent_alpha / sqrt(n - 1);
end
v = v / norm(v);
Z0 = v;
end
