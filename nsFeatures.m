function [F, M, X, Sm] = nsFeatures(noisyFile, cleanFile)
% nsFeatures  Bir klibin ag girdisini (ve varsa hedef maskesini) hesaplar.
%
%   [F, M, X] = nsFeatures(noisyFile, cleanFile)
%   [F, ~, X] = nsFeatures(noisyFile)            % temiz ses yoksa
%
%   F : ag girdisi, gurultulu spektrogramin log-genligi  (zaman x 257)
%   M : hedef maske, 0-1 arasi                            (zaman x 257)
%   X : gurultulu sesin karmasik STFT'si                  (257 x zaman)
%       (maskeyi uygulayip sese geri donmek icin lazim)
%   Sm: temiz sesin genlik spektrogrami                   (zaman x 257)

    fs = 16000;  nfft = 512;  hop = 256;
    win = hann(nfft, 'periodic');
    p = {'Window', win, 'OverlapLength', nfft-hop, ...
         'FFTLength', nfft, 'FrequencyRange', 'onesided'};

    x = audioread(noisyFile);
    X = stft(x, fs, p{:});
    F = single(log10(abs(X) + 1e-6)).';        % zaman x frekans

    M = [];  Sm = [];
    if nargin > 1
        s = audioread(cleanFile);
        S = stft(s, fs, p{:});
        M = single(min(abs(S) ./ (abs(X) + eps), 1)).';
        Sm = single(abs(S)).';
    end
end
