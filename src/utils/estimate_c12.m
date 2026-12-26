function c12 = estimate_c12(Ls, gammas)
%ESTIMATE_C12 Compute C_{1,2} = sum_k gamma_k ||L_k||_2^2.
c12 = 0.0;
for k = 1:numel(Ls)
    gk = gammas(k);
    if gk <= 0.0
        continue;
    end
    Lk = Ls{k};
    m = size(Lk, 1);
    if m <= 256
        s0 = norm(full(Lk), 2);
    else
        try
            s0 = svds(Lk, 1, 'largest', 'Tolerance', 1e-4);
        catch
            rng(0, 'twister');
            v = randn(m, 1) + 1i * randn(m, 1);
            v = v / norm(v);
            s0 = 0.0;
            for it = 1:30
                w = Lk * v;
                s0 = norm(w);
                if s0 == 0.0
                    break;
                end
                v = Lk' * w;
                nv = norm(v);
                if nv == 0.0
                    break;
                end
                v = v / nv;
            end
        end
    end
    c12 = c12 + gk * (s0^2);
end
end
