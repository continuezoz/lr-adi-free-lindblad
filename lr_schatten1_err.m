function err = lr_schatten1_err(Za, Zb)
%LR_SCHATTEN1_ERR Exact Schatten-1 norm ||Za*Za' - Zb*Zb'||_1 via economy QR.
G = [Za, Zb];
[~, R] = qr(G, 0);
sgn = [ones(1, size(Za, 2)), -ones(1, size(Zb, 2))];
S = (R .* sgn) * R';
S = 0.5 * (S + S');
ev = eig(S);
err = sum(abs(real(ev)));
end
