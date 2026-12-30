function cache = compute_free_schur_cache(A, Ls, gammas)
%COMPUTE_FREE_SCHUR_CACHE One-time offline Schur factorization for time-independent FREE.
%   Computes A = U * T * U' (complex Schur form, T upper triangular) and
%   transforms jump operators L_tilde{k} = U' * L{k} * U so each online FREE
%   step solves the triangular Lyapunov equation T*W + W*T' = C via LAPACK
%   ztrsyl (using the Bartels-Stewart reversal permutation T2 = J*T'*J).

t0 = tic;
Ad = full(A);
[U, Ts] = schur(Ad, 'complex');
T2 = Ts(end:-1:1, end:-1:1)';
K = numel(Ls);
Lts = cell(K, 1);
for k = 1:K
    if gammas(k) > 0.0
        Lts{k} = U' * (full(Ls{k}) * U);
    else
        Lts{k} = [];
    end
end
offline_time = toc(t0);

cache = struct('U', U, 'Ts', Ts, 'T2', T2, 'Lts', {Lts}, 'offline_time', offline_time);
end
