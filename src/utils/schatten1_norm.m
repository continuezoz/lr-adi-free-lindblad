function val = schatten1_norm(X)
%SCHATTEN1_NORM Schatten-1 (trace / nuclear) norm ||X||_1 = sum(svd(X)).
val = sum(svd(X));
end
