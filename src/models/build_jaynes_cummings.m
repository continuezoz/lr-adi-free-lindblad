function [H, A, Ls, gammas, Z0, n_op, sz_op] = build_jaynes_cummings( ...
    N_c, omega_c, omega_q, g_jc, omega_d, gamma_down, gamma_up, kappa_q, gamma_phi, init_n)
%BUILD_JAYNES_CUMMINGS Driven-dissipative Jaynes-Cummings in interleaved basis.
if nargin < 2, omega_c = 1.0; end
if nargin < 3, omega_q = 1.0; end
if nargin < 4, g_jc = 0.6; end
if nargin < 5, omega_d = 0.8; end
if nargin < 6, gamma_down = 0.5; end
if nargin < 7, gamma_up = 0.08; end
if nargin < 8, kappa_q = 0.35; end
if nargin < 9, gamma_phi = 0.15; end
if nargin < 10, init_n = 3; end

sqrt_n = sqrt((1:N_c-1).');
a_c = spdiags([0; sqrt_n], 1, N_c, N_c);
adag_c = a_c';
n_c = spdiags((0:N_c-1).', 0, N_c, N_c);
I_c = speye(N_c);

I_q = speye(2);
sz_q = sparse([-1.0, 0.0; 0.0, 1.0]);
sp_q = sparse([0.0, 0.0; 1.0, 0.0]);
sm_q = sp_q';

a = kron(a_c, I_q);
adag = kron(adag_c, I_q);
n_op = kron(n_c, I_q);
sz_op = kron(I_c, sz_q);
sp_op = kron(I_c, sp_q);
sm_op = kron(I_c, sm_q);

H = omega_c * n_op + 0.5 * omega_q * sz_op + g_jc * (a * sp_op + adag * sm_op) + omega_d * (a + adag);
Ls = {a, adag, sm_op, sz_op};
gammas = [gamma_down, gamma_up, kappa_q, gamma_phi];

A = -1i * H;
for k = 1:numel(Ls)
    if gammas(k) > 0.0
        A = A - 0.5 * gammas(k) * (Ls{k}' * Ls{k});
    end
end

alpha = sqrt(double(init_n));
v = zeros(N_c, 1);
v(1) = 1.0;
for n = 2:N_c
    v(n) = v(n - 1) * alpha / sqrt(n - 1);
end
v = v / norm(v);
q_up = [0.0; 1.0];
Z0 = kron(v, q_up);
end
