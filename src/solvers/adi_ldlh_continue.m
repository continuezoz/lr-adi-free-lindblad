function [B, X_list, alpha_list, k, conv, beta, rel_res] = adi_ldlh_continue( ...
    B, D_diag, shifts, lus, eta_adi, beta0, X_list, alpha_list, k_start, j_max, res_norm)
%ADI_LDLH_CONTINUE Algorithm 1: Complex Hermitian LDL^H-ADI with continuation.
%   Assumes D = diag(D_diag) is real diagonal (e.g., J_n = blkdiag(-I_r, I_r)).

if nargin < 10 || isempty(j_max)
    j_max = 80;
end
if nargin < 11 || isempty(res_norm)
    res_norm = 'trace';
end

if beta0 == 0.0
    k = k_start;
    conv = true;
    beta = 0.0;
    rel_res = 0.0;
    return;
end

d_row = D_diag(:).';
[~, RB] = qr(B, 0);
core = (RB .* d_row) * RB';
beta = eval_matrix_norm(core, res_norm);
k = k_start;
num_s = numel(shifts);

while beta > eta_adi * beta0 && k < j_max
    s_idx = mod(k, num_s) + 1;
    p = shifts(s_idx);
    lu_s = lus{s_idx};
    X = lu_s.Q * (lu_s.U \ (lu_s.L \ (lu_s.P * (B ./ lu_s.dR))));
    re_p = real(p);
    B = B - (2.0 * re_p) * X;
    X_list{end + 1} = X; %#ok<AGROW>
    alpha_list(end + 1) = -2.0 * re_p; %#ok<AGROW>
    [~, RB] = qr(B, 0);
    core = (RB .* d_row) * RB';
    beta = eval_matrix_norm(core, res_norm);
    k = k + 1;
end

conv = (beta <= eta_adi * beta0);
rel_res = beta / beta0;
end

function val = eval_matrix_norm(X, kind)
s = svd(X);
switch kind
    case 'trace'
        val = sum(s);
    case 'fro'
        val = sqrt(sum(s .* s));
    case 'spec'
        if isempty(s)
            val = 0.0;
        else
            val = s(1);
        end
    otherwise
        error('adi_ldlh_continue:UnknownNorm', 'Unknown norm kind: %s', kind);
end
end
