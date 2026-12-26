function [H, A, Ls, gammas, Z0, n_op, sz_op, P1_op, P2_op] = build_fast_reset_jc( ...
    N_c, delta_c, delta_q, g_jc, omega_d, gamma_down, gamma_up, kappa_q, gamma_phi, alpha1, alpha2)
%BUILD_FAST_RESET_JC Two-timescale fast-reset (Purcell) Jaynes-Cummings model.
if nargin < 2, delta_c = 0.1; end
if nargin < 3, delta_q = 0.1; end
if nargin < 4, g_jc = 0.1; end
if nargin < 5, omega_d = 0.05; end
if nargin < 6, gamma_down = 0.05; end
if nargin < 7, gamma_up = 0.02; end
if nargin < 8, kappa_q = 800.0; end
if nargin < 9, gamma_phi = 0.02; end
if nargin < 10, alpha1 = 2.0; end
if nargin < 11, alpha2 = -2.0; end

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

H = delta_c * n_op + 0.5 * delta_q * sz_op + g_jc * (a * sp_op + adag * sm_op) + omega_d * (a + adag);
Ls = {a, adag, sm_op, sz_op};
gammas = [gamma_down, gamma_up, kappa_q, gamma_phi];

A = -1i * H;
for k = 1:numel(Ls)
    if gammas(k) > 0.0
        A = A - 0.5 * gammas(k) * (Ls{k}' * Ls{k});
    end
end

v1 = coherent_vec(N_c, alpha1);
v2 = coherent_vec(N_c, alpha2);
q_dn = [1.0; 0.0];
q_up = [0.0; 1.0];
b1 = kron(v1, q_up);
b2 = kron(v2, q_dn);
Z0 = [b1, b2] / sqrt(2.0);

% Keep branch projectors sparse-friendly using low-rank factors (or sparse matrices)
% Note: P1_op = kron(v1*v1', I_2) is only rank 2, so store as sparse with cutoff 1e-16
v1s = sparse(v1 .* (abs(v1) > 1e-16));
v2s = sparse(v2 .* (abs(v2) > 1e-16));
P1_op = kron(v1s * v1s', I_q);
P2_op = kron(v2s * v2s', I_q);
end

function v = coherent_vec(N_c, alpha)
v = zeros(N_c, 1);
v(1) = 1.0;
for n = 2:N_c
    v(n) = v(n - 1) * alpha / sqrt(n - 1);
end
v = v / norm(v);
end
