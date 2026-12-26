function [H, A, Ls, gammas, Z0] = build_ising_chain(d, K, a, b, g, gamma, coupling, jump_type)
%BUILD_ISING_CHAIN K-qudit X-X Ising chain (Chen et al., SISC 2026, eq. (6.1)).
if nargin < 7, coupling = 'all_to_all'; end
if nargin < 8, jump_type = 'dephasing'; end

m = d^K;
j = 0.5 * (d - 1);
jz_diag = arrayfun(@(p) j - p, 0:d-1).';
Jz = spdiags(jz_diag, 0, d, d);
jp_vals = arrayfun(@(p) sqrt((p + 1) * (d - 1 - p)), 0:d-2).';
Jp = spdiags([0; jp_vals], 1, d, d);
Jx = 0.5 * (Jp + Jp');

Jz_sites = cell(K, 1);
Jx_sites = cell(K, 1);
for k = 1:K
    Jz_sites{k} = kron_site(Jz, k, K, d);
    Jx_sites{k} = kron_site(Jx, k, K, d);
end

H = sparse(m, m);
for k = 1:K
    H = H + a * Jz_sites{k} + b * (Jz_sites{k} * Jz_sites{k});
end
switch coupling
    case 'all_to_all'
        for k = 1:K-1
            for l = k+1:K
                H = H + g * (Jx_sites{k} * Jx_sites{l});
            end
        end
    case 'nn'
        for k = 1:K-1
            H = H + g * (Jx_sites{k} * Jx_sites{k+1});
        end
    otherwise
        error('build_ising_chain:UnknownCoupling', 'Unknown coupling: %s', coupling);
end

switch jump_type
    case 'dephasing'
        Ls = Jz_sites;
    case 'amplitude_damping'
        if d ~= 2
            error('build_ising_chain:InvalidDim', 'amplitude_damping requires d == 2.');
        end
        sm = sparse([0.0, 0.0; 1.0, 0.0]);
        Ls = cell(K, 1);
        for k = 1:K
            Ls{k} = kron_site(sm, k, K, d);
        end
    otherwise
        error('build_ising_chain:UnknownJump', 'Unknown jump_type: %s', jump_type);
end
gammas = gamma * ones(1, K);

A = -1i * H;
for k = 1:K
    if gammas(k) > 0.0
        A = A - 0.5 * gammas(k) * (Ls{k}' * Ls{k});
    end
end

Z0 = zeros(m, 1);
Z0(1) = 1.0 / sqrt(2.0);
Z0(end) = 1.0 / sqrt(2.0);
end

function out = kron_site(op, site, K, d)
% 1-indexed site matching Python's 0-indexed site = 0..K-1
left_dim = d^(site - 1);
right_dim = d^(K - site);
out = op;
if left_dim > 1
    out = kron(speye(left_dim), out);
end
if right_dim > 1
    out = kron(out, speye(right_dim));
end
end
