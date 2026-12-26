function [Z, sn, r] = compress_psd_factor(G, eps_cmp)
%COMPRESS_PSD_FACTOR Economy QR + SVD truncation with exact Schatten-1 tolerance.
[Q, R] = qr(G, 0);
[U, S, ~] = svd(R, 'econ');
s = diag(S);
evals = s .* s;
n_e = numel(evals);
tail = zeros(n_e + 1, 1);
for i = n_e:-1:1
    tail(i) = tail(i + 1) + evals(i);
end
r = n_e;
for cand = 1:n_e
    if tail(cand + 1) <= eps_cmp
        r = cand;
        break;
    end
end
Z_hat = Q * (U(:, 1:r) .* s(1:r).');
sn = sum(evals(1:r));
Z = Z_hat / sqrt(max(sn, 1e-300));
end
