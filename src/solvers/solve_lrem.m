function out = solve_lrem(A, Ls, gammas, Z0, T, tau, eps_cmp, obs_ops, record_every)
%SOLVE_LREM Second-order low-rank exponential midpoint (LREM) integrator.
%   Implements the forward LREM scheme (Chen & Borzi, arXiv:2506.00346,
%   eqs. (3.15a)-(3.15e)) for time-independent A and gamma_k:
%     G_n        = T_eps([sqrt(tau*gamma_k) L_k X_n])
%     X_{n+1/2}  = T_eps(exp((tau/2)*A) [X_n, sqrt(0.5)*G_n])
%     G_{n+1/2}  = T_eps([sqrt(tau*gamma_k) L_k X_{n+1/2}])
%     X_hat      = T_eps([exp(tau*A)*X_n, exp((tau/2)*A)*G_{n+1/2}])
%     X_{n+1}    = X_hat / ||X_hat||_F.
%   Reuses V_{n,1/2} = exp((tau/2)*A)*X_n so exp(tau*A)*X_n = exp((tau/2)*A)*V_{n,1/2}.

if nargin < 8
    obs_ops = [];
end
if nargin < 9 || isempty(record_every)
    record_every = 1;
end

N = round(T / tau);
K = numel(Ls);
X = Z0;
max_rank = size(X, 2);
max_cols = 0;
max_tr_drift = 0.0;
n_expm = 0;
tol_exp = 2^-53;
half_tau = 0.5 * tau;
sq_half = sqrt(0.5);

has_obs = ~isempty(obs_ops);
if has_obs
    obs_names = fieldnames(obs_ops);
    n_obs = numel(obs_names);
    hist_t = 0.0;
    hist_obs = struct();
    for oi = 1:n_obs
        nm = obs_names{oi};
        hist_obs.(nm) = real(sum(conj(X) .* (obs_ops.(nm) * X), 'all'));
    end
end

t0 = tic;
for n = 1:N
    rn = size(X, 2);

    % (3.15a) G_n = T_eps([sqrt(tau*gamma_k)*L_k*X_n])
    g_blocks = cell(1, K);
    ng = 0;
    for k = 1:K
        if gammas(k) > 0.0
            ng = ng + 1;
            g_blocks{ng} = sqrt(tau * gammas(k)) * (Ls{k} * X);
        end
    end
    if ng > 0
        G_raw = [g_blocks{1:ng}];
        max_cols = max(max_cols, size(G_raw, 2));
        G_n = truncate_factor(G_raw, eps_cmp, false);
    else
        G_n = zeros(size(X, 1), 0);
    end

    % (3.15b) [V_half, W_half] = exp((tau/2)*A)*[X_n, sqrt(0.5)*G_n]
    rhs1 = [X, sq_half * G_n];
    n_expm = n_expm + size(rhs1, 2);
    E1 = expmv_action(half_tau, A, rhs1, tol_exp);
    V_half = E1(:, 1:rn);
    X_half = truncate_factor(E1, eps_cmp, true);

    % (3.15c)-(3.15d) G_{n+1/2} = T_eps([sqrt(tau*gamma_k)*L_k*X_{n+1/2}])
    g2_blocks = cell(1, K);
    ng2 = 0;
    for k = 1:K
        if gammas(k) > 0.0
            ng2 = ng2 + 1;
            g2_blocks{ng2} = sqrt(tau * gammas(k)) * (Ls{k} * X_half);
        end
    end
    if ng2 > 0
        G2_raw = [g2_blocks{1:ng2}];
        max_cols = max(max_cols, size(G2_raw, 2));
        G_half = truncate_factor(G2_raw, eps_cmp, false);
    else
        G_half = zeros(size(X, 1), 0);
    end

    % X_tilde = [exp(tau*A)*X_n, exp((tau/2)*A)*G_{n+1/2}]
    rhs2 = [V_half, G_half];
    n_expm = n_expm + size(rhs2, 2);
    X_tilde = expmv_action(half_tau, A, rhs2, tol_exp);
    max_cols = max(max_cols, size(X_tilde, 2));

    % (3.15e) X_hat = T_eps(X_tilde), X_{n+1} = X_hat / ||X_hat||_F
    [X, sn, r] = compress_psd_factor(X_tilde, eps_cmp);
    max_rank = max(max_rank, r);
    max_tr_drift = max(max_tr_drift, abs(sn - 1.0));

    if has_obs && (mod(n, record_every) == 0 || n == N)
        hist_t(end + 1) = n * tau; %#ok<AGROW>
        for oi = 1:n_obs
            nm = obs_names{oi};
            hist_obs.(nm)(end + 1) = real(sum(conj(X) .* (obs_ops.(nm) * X), 'all'));
        end
    end
end
elapsed = toc(t0);

out = struct('Z', X, 'time_online', elapsed, 'time_offline', 0.0, ...
             'max_rank', max_rank, 'max_cols', max_cols, ...
             'max_tr_drift', max_tr_drift, 'n_expm_vecs', n_expm);
if has_obs
    out.hist_t = hist_t;
    out.hist_obs = hist_obs;
end
end

function X_hat = truncate_factor(G, eps_cmp, keep_one)
%TRUNCATE_FACTOR Unnormalized SVD compression T_eps(G) in Schatten-1 norm.
if isempty(G) || size(G, 2) == 0
    X_hat = G;
    return;
end
[Q, R] = qr(G, 0);
[U, S, ~] = svd(R, 'econ');
s = diag(S);
evals = s .* s;
n_e = numel(evals);
tail = zeros(n_e + 1, 1);
for i = n_e:-1:1
    tail(i) = tail(i + 1) + evals(i);
end
r_min = 0;
if keep_one
    r_min = 1;
end
r = n_e;
for cand = r_min:n_e
    if tail(cand + 1) <= eps_cmp
        r = cand;
        break;
    end
end
if r == 0
    X_hat = zeros(size(G, 1), 0);
else
    X_hat = Q * (U(:, 1:r) .* s(1:r).');
end
end
