function [shifts, lus, offline_time, avg_fillin, avg_lu_nnz] = compute_adi_shifts_and_lus(A, num_shifts, exact_eig)
%COMPUTE_ADI_SHIFTS_AND_LUS Greedy Penzl minimax complex shifts + UMFPACK LUs.
%   For m <= 256 (or exact_eig == true), uses eig(full(A)).
%   For m > 256, uses deterministic 30-step Arnoldi on A and 20-step Arnoldi
%   on A^{-1} via a single UMFPACK sparse LU factorization of A.

if nargin < 2 || isempty(num_shifts)
    num_shifts = 12;
end
m = size(A, 1);
if nargin < 3 || isempty(exact_eig)
    exact_eig = (m <= 256);
end

t0 = tic;
if exact_eig
    eigs_all = eig(full(A));
    if any(real(eigs_all) >= -1e-12)
        error('compute_adi_shifts_and_lus:NotHurwitz', ...
              'Generator A is not strictly Hurwitz (max Re(lambda) = %.3e).', max(real(eigs_all)));
    end
else
    e_a = arnoldi_ritz(@(v) A * v, m, min(30, m - 1), 42);
    eigs_all = e_a;
    try
        [L0, U0, P0, Q0, R0] = lu(A);
        dR0 = full(diag(R0));
        e_inv = arnoldi_ritz(@(v) Q0 * (U0 \ (L0 \ (P0 * (v ./ dR0)))), m, min(20, m - 1), 43);
        e_inv = e_inv(abs(e_inv) > 1e-14);
        if ~isempty(e_inv)
            eigs_all = [eigs_all; 1 ./ e_inv];
        end
    catch
    end
end

eigs_all = eigs_all(real(eigs_all) < -1e-12);
if isempty(eigs_all)
    error('compute_adi_shifts_and_lus:NoHurwitzEigs', ...
          'No strictly Hurwitz eigenvalues found for ADI shift selection.');
end

n_e = numel(eigs_all);
n_pick = min(num_shifts, n_e);
chosen = zeros(n_pick, 1);
[~, idx0] = max(abs(eigs_all));
chosen(1) = idx0;
shifts = conj(eigs_all(idx0));
n_chosen = 1;

vals = ones(n_e, 1);
for s = 2:n_pick
    lam_last = eigs_all(chosen(n_chosen));
    p_last = shifts(n_chosen);
    denom = abs(eigs_all + p_last);
    denom(denom < 1e-30) = 1e-30;
    vals = vals .* (abs(eigs_all - lam_last) ./ denom);
    vals(chosen(1:n_chosen)) = -1.0;
    [vmax, next_idx] = max(vals);
    if vmax <= 0.0
        break;
    end
    n_chosen = n_chosen + 1;
    chosen(n_chosen) = next_idx;
    shifts(n_chosen, 1) = conj(eigs_all(next_idx));
end

I = speye(m);
lus = cell(n_chosen, 1);
total_lu_nnz = 0;
for j = 1:n_chosen
    [L, U, P, Q, R] = lu(A + shifts(j) * I);
    dR = full(diag(R));
    lus{j} = struct('L', L, 'U', U, 'P', P, 'Q', Q, 'dR', dR);
    total_lu_nnz = total_lu_nnz + nnz(L) + nnz(U);
end

offline_time = toc(t0);
avg_lu_nnz = round(total_lu_nnz / n_chosen);
avg_fillin = (total_lu_nnz / n_chosen) / max(nnz(A), 1);
end

function ritz = arnoldi_ritz(matvec, m, k_steps, seed)
rng(seed, 'twister');
k_max = min(k_steps, m);
v0 = randn(m, 1) + 1i * randn(m, 1);
v0 = v0 / norm(v0);
V = zeros(m, k_max + 1);
H = zeros(k_max + 1, k_max);
V(:, 1) = v0;
k_actual = 0;
for j = 1:k_max
    w = matvec(V(:, j));
    for pass = 1:2
        proj = V(:, 1:j)' * w;
        H(1:j, j) = H(1:j, j) + proj;
        w = w - V(:, 1:j) * proj;
    end
    h_next = norm(w);
    H(j + 1, j) = h_next;
    k_actual = j;
    if h_next < 1e-13
        break;
    end
    V(:, j + 1) = w / h_next;
end
ritz = eig(H(1:k_actual, 1:k_actual));
end
