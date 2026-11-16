function M = nsPredictMask(model, F)
% nsPredictMask  Bir modelin maskesini hesaplar (257 x zaman, 0-1 arasi).
%
%   model : model dosyasindan yuklenen yapi (net, mu, sigma ve varsa
%           maskPower, lookahead alanlari)
%   F     : nsFeatures'in verdigi ag girdisi (zaman x 257)
%
% Ileriye bakis (lookahead) varsa: ag, t anindaki girdiyi gorunce
% (t - lookahead) aninin maskesini uretir. Bu fonksiyon ciktiyi geri
% kaydirarak her maskeyi kendi zaman dilimine hizalar.

    p = 1;  k = 0;
    if isfield(model, 'maskPower'), p = model.maskPower; end
    if isfield(model, 'lookahead'), k = model.lookahead; end

    Fn = single((F - model.mu) ./ model.sigma);
    if k > 0
        Fn = [Fn; repmat(Fn(end, :), k, 1)];      % son dilimlerin maskesi icin sona ekleme
    end

    M = predict(model.net, dlarray(Fn, "TC"));
    M = squeeze(double(gather(extractdata(M)))) .^ p;
    if size(M, 1) ~= size(F, 2), M = M.'; end     % 257 x zaman
    if k > 0
        M = M(:, k+1:end);                        % geri kaydir
    end
end
