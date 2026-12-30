function [hist_t, hist_obs, rhoT] = compute_exact_trajectory(A, Ls, gammas, Z0, T, dt_out, obs_ops)
%COMPUTE_EXACT_TRAJECTORY Exact rho(t) and observables on a uniform output grid via sparse Liouvillian expmv.
m = size(A, 1);
I = speye(m);
Lcal = kron(I, A) + kron(conj(A), I);
for k = 1:numel(Ls)
    if gammas(k) > 0.0
        Lk = Ls{k};
        Lcal = Lcal + gammas(k) * kron(conj(Lk), Lk);
    end
end

n_out = round(T / dt_out);
rho = Z0 * Z0';
v = rho(:);
obs_names = fieldnames(obs_ops);
n_obs = numel(obs_names);
hist_t = zeros(1, n_out + 1);
hist_obs = struct();
for oi = 1:n_obs
    nm = obs_names{oi};
    hist_obs.(nm) = zeros(1, n_out + 1);
    hist_obs.(nm)(1) = real(trace(obs_ops.(nm) * rho));
end

for step = 1:n_out
    v = expmv_action(dt_out, Lcal, v, 2^-53);
    rho = reshape(v, m, m);
    rho = 0.5 * (rho + rho');
    hist_t(step + 1) = step * dt_out;
    for oi = 1:n_obs
        nm = obs_names{oi};
        hist_obs.(nm)(step + 1) = real(trace(obs_ops.(nm) * rho));
    end
end
rhoT = rho;
end
