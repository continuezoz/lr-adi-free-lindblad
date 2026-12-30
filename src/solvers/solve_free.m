function out = solve_free(A, Ls, gammas, Z0, T, tau, schur_cache)
%SOLVE_FREE Dense Bartels-Stewart FREE baseline with cached Schur factorization.
%   Uses the one-time complex Schur decomposition A = U*T*U' (computed offline
%   via compute_free_schur_cache when provided, or on the fly otherwise) and
%   solves each step's triangular Lyapunov equation T*W + W*T' = C directly
%   via the Bartels-Stewart reversal trick T*(W*J) + (W*J)*(J*T'*J) = C*J,
%   dispatching straight to LAPACK ztrsyl without recomputing Schur forms.

if nargin < 7 || isempty(schur_cache)
    schur_cache = compute_free_schur_cache(A, Ls, gammas);
end

U = schur_cache.U;
Ts = schur_cache.Ts;
T2 = schur_cache.T2;
Lts = schur_cache.Lts;
K = numel(Ls);
N = round(T / tau);

t0 = tic;
ET = expm(tau * Ts);
Zt = U' * Z0;
rhot = Zt * Zt';
max_lyap_res = 0.0;
max_tr_drift = 0.0;
Wt1 = [];
rhs1 = [];
for n = 1:N
    rho_tilde = ET * rhot * ET';
    rhs = rho_tilde - rhot;
    W_rev = sylvester(Ts, T2, rhs(:, end:-1:1));
    Wt = W_rev(:, end:-1:1);
    if n == 1
        Wt1 = Wt;
        rhs1 = rhs;
    end
    rho_next = rho_tilde;
    for k = 1:K
        if gammas(k) > 0.0
            rho_next = rho_next + gammas(k) * (Lts{k} * Wt * Lts{k}');
        end
    end
    rhot = rho_next;
    max_tr_drift = max(max_tr_drift, abs(trace(rhot) - 1.0));
end
rho = U * rhot * U';
rho = 0.5 * (rho + rho');
elapsed = toc(t0);
max_lyap_res = norm(Ts * Wt1 + Wt1 * Ts' - rhs1, 'fro');

out = struct('rho', rho, 'time_online', elapsed, ...
             'time_offline', schur_cache.offline_time, ...
             'max_tr_drift', max_tr_drift, 'max_lyap_res', max_lyap_res);
end
