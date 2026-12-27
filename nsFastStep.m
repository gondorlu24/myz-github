function [m, h1, h2] = nsFastStep(P, f, h1, h2)
% nsFastStep  Agi tek bir zaman dilimi icin calistirir.
%   f      : normalize edilmis girdi (257 x 1)
%   m      : ag ciktisi (257 x 1); maske = m .^ maskPower
%   h1, h2 : GRU hafizalari, bir sonraki cagriya aynen verilir
    a = f;
    for c = 1:3
        z = zeros(2, size(a, 2), 'single');
        a = [z; a; z];
        id = P.idx{c};
        a = max(reshape(a(id(:), :), size(id, 1), []) * P.W{c} + P.b{c}, 0);
    end
    if P.rowFlat, a = a.'; end
    a  = max(P.W1 * a(:) + P.b1, 0);
    h1 = nsGRU(P.g1, a,  h1, P.flipZ);
    h2 = nsGRU(P.g2, h1, h2, P.flipZ);
    m  = 1 ./ (1 + exp(-(P.W2 * h2 + P.b2)));
end

function h = nsGRU(g, x, h, flipZ)
    n = numel(h);
    a = g{1} * x + g{3};
    b = g{2} * h;
    r = 1 ./ (1 + exp(-(a(1:n) + b(1:n))));
    z = 1 ./ (1 + exp(-(a(n+1:2*n) + b(n+1:2*n))));
    c = tanh(a(2*n+1:end) + r .* b(2*n+1:end));
    if flipZ, z = 1 - z; end
    h = (1 - z) .* h + z .* c;
end
