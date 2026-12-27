function P = nsFastNet(mdl)
% nsFastNet  Evrisim + GRU aginin agirliklarini nsFastStep icin duz matrislere
%            cevirir ve sonucun predict ile ayni oldugunu dogrular.
%
%   mdl : model dosyasindan yuklenen yapi (net, mu, sigma)

    P = nsGetWeights(mdl.net);
    P = nsCheckVariant(P, mdl);
end

function P = nsGetWeights(net)
% Agirliklari agdan cikarir: 3 evrisim, 1 tam bagli, 2 GRU, 1 tam bagli katman.
    v = cellfun(@(a) single(gather(extractdata(a))), net.Learnables.Value, 'UniformOutput', false);
    assert(numel(v) == 16, 'Bu betik evrisimli (crn) model bekliyor.');
    strides = [1 2 2];
    n = 257;
    for c = 1:3
        W = v{2*c-1};
        k = size(W, 1);  nOut = size(W, 3);
        P.W{c} = reshape(W, [], nOut);
        P.b{c} = reshape(v{2*c}, 1, []);
        nNew = ceil(n / strides(c));
        P.idx{c} = (0:nNew-1)' * strides(c) + (1:k);   % her cikis noktasinin baktigi komsular
        n = nNew;
    end
    P.W1 = v{7};    P.b1 = v{8}(:);
    P.g1 = {v{9},  v{10}, v{11}(:)};
    P.g2 = {v{12}, v{13}, v{14}(:)};
    P.W2 = v{15};   P.b2 = v{16}(:);
    P.nH = size(P.g1{2}, 2);
    P.flipZ = false;  P.rowFlat = false;
end

function P = nsCheckVariant(P, mdl)
% Hesabin MATLAB'in kendi predict sonucuyla ayni oldugunu dogrular.
    rs  = RandStream('twister', 'Seed', 0);
    Fn  = randn(rs, 60, 257, 'single');
    ref = squeeze(double(gather(extractdata(predict(mdl.net, dlarray(Fn, "TC"))))));
    if size(ref, 2) ~= 257, ref = ref.'; end
    best = inf;
    for flipZ = [false true]
        for rowFlat = [false true]
            Q = P;  Q.flipZ = flipZ;  Q.rowFlat = rowFlat;
            h1 = zeros(P.nH, 1, 'single');  h2 = h1;
            out = zeros(size(ref));
            for t = 1:size(Fn, 1)
                [m, h1, h2] = nsFastStep(Q, Fn(t, :).', h1, h2);
                out(t, :) = m;
            end
            err = max(abs(out(:) - ref(:)));
            if err < best, best = err;  bestP = Q; end
        end
    end
    fprintf('predict ile en buyuk maske farki: %.1e\n', best);
    assert(best < 1e-3, 'Hizli hesap predict ile ayni sonucu vermedi (fark %.1e).', best);
    P = bestP;
end
