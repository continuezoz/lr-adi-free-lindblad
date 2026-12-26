function [H, A, Ls, gammas, Z0] = build_1d_dissipative_chain(m, J, omega_grad, gamma_r, gamma_l, gamma_d)
%BUILD_1D_DISSIPATIVE_CHAIN 1D open tight-binding chain with O(1) stiffness in m.
if nargin < 2, J = 0.5; end
if nargin < 3, omega_grad = 0.2; end
if nargin < 4, gamma_r = 8.0; end
if nargin < 5, gamma_l = 4.0; end
if nargin < 6, gamma_d = 4.0; end

shift_up = spdiags(ones(m, 1), 1, m, m);
shift_dn = shift_up';
idx = (0:m-1).';
w = omega_grad * sin(2.0 * pi * idx / max(m, 1));
H = -J * (shift_up + shift_dn) + spdiags(w, 0, m, m);

stag = (-1.0).^idx;
L3 = spdiags(stag, 0, m, m);
Ls = {shift_up, shift_dn, L3};
gammas = [gamma_r, gamma_l, gamma_d];

A = -1i * H;
for k = 1:numel(Ls)
    if gammas(k) > 0.0
        A = A - 0.5 * gammas(k) * (Ls{k}' * Ls{k});
    end
end

sigma0 = 4.0;
k0 = 0.4;
center = 0.5 * (m - 1);
env = exp(-0.5 * ((idx - center) / sigma0).^2) .* exp(1i * k0 * (idx - center));
env = env / norm(env);
Z0 = env;
end
