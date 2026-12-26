function out = solve_lree_variant(variant, A, Ls, gammas, Z0, T, tau, eps_cmp, obs_ops, record_every)
%SOLVE_LREE_VARIANT Run LREE, LREE-Trap, LREE-Mid, or LREE-GL2 baselines.
if nargin < 9
    obs_ops = [];
end
if nargin < 10 || isempty(record_every)
    record_every = 1;
end

N = round(T / tau);
K = numel(Ls);
Z = Z0;
max_rank = size(Z, 2);
max_cols = 0;
max_tr_drift = 0.0;
n_expm = 0;
s1_gl = 0.5 * tau * (1.0 - 1.0 / sqrt(3.0));
s2_gl = 0.5 * tau * (1.0 + 1.0 / sqrt(3.0));
tol_exp = 2^-53;

has_obs = ~isempty(obs_ops);
if has_obs
    obs_names = fieldnames(obs_ops);
    n_obs = numel(obs_names);
    hist_t = 0.0;
    hist_obs = struct();
    for oi = 1:n_obs
        nm = obs_names{oi};
        hist_obs.(nm) = real(sum(conj(Z) .* (obs_ops.(nm) * Z), 'all'));
    end
end

t0 = tic;
for n = 1:N
    rn = size(Z, 2);
    blocks = cell(1, 1 + 2 * K);
    nb = 0;
    switch variant
        case 'LREE'
            V = expmv_action(tau, A, Z, tol_exp);
            n_expm = n_expm + rn;
            nb = nb + 1; blocks{nb} = V;
            for k = 1:K
                nb = nb + 1; blocks{nb} = sqrt(gammas(k) * tau) * (Ls{k} * V);
            end
        case 'LREE-Trap'
            V = expmv_action(tau, A, Z, tol_exp);
            n_expm = n_expm + rn;
            nb = nb + 1; blocks{nb} = V;
            for k = 1:K
                c = sqrt(0.5 * gammas(k) * tau);
                nb = nb + 1; blocks{nb} = c * (Ls{k} * Z);
                nb = nb + 1; blocks{nb} = c * (Ls{k} * V);
            end
        case 'LREE-Mid'
            V_half = expmv_action(0.5 * tau, A, Z, tol_exp);
            V = expmv_action(0.5 * tau, A, V_half, tol_exp);
            n_expm = n_expm + 2 * rn;
            nb = nb + 1; blocks{nb} = V;
            for k = 1:K
                nb = nb + 1; blocks{nb} = sqrt(gammas(k) * tau) * (Ls{k} * V_half);
            end
        case 'LREE-GL2'
            V1 = expmv_action(s1_gl, A, Z, tol_exp);
            V2 = expmv_action(s2_gl - s1_gl, A, V1, tol_exp);
            V = expmv_action(tau - s2_gl, A, V2, tol_exp);
            n_expm = n_expm + 3 * rn;
            nb = nb + 1; blocks{nb} = V;
            for k = 1:K
                c = sqrt(0.5 * gammas(k) * tau);
                nb = nb + 1; blocks{nb} = c * (Ls{k} * V1);
                nb = nb + 1; blocks{nb} = c * (Ls{k} * V2);
            end
        otherwise
            error('solve_lree_variant:UnknownVariant', 'Unknown variant: %s', variant);
    end

    G = [blocks{1:nb}];
    max_cols = max(max_cols, size(G, 2));
    [Z, sn, r] = compress_psd_factor(G, eps_cmp);
    max_rank = max(max_rank, r);
    max_tr_drift = max(max_tr_drift, abs(sn - 1.0));

    if has_obs && (mod(n, record_every) == 0 || n == N)
        hist_t(end + 1) = n * tau; %#ok<AGROW>
        for oi = 1:n_obs
            nm = obs_names{oi};
            hist_obs.(nm)(end + 1) = real(sum(conj(Z) .* (obs_ops.(nm) * Z), 'all'));
        end
    end
end
elapsed = toc(t0);

out = struct('Z', Z, 'time_online', elapsed, 'time_offline', 0.0, ...
             'max_rank', max_rank, 'max_cols', max_cols, ...
             'max_tr_drift', max_tr_drift, 'n_expm_vecs', n_expm);
if has_obs
    out.hist_t = hist_t;
    out.hist_obs = hist_obs;
end
end
