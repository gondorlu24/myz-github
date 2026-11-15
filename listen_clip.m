%% listen_clip.m
% Bir test klibini uc haliyle calar: gurultulu -> modelin ciktisi -> temiz.
% Sadece asagidaki ilk satiri degistirip calistirman yeterli.

clipName  = 'test_00426.wav';      % <-- dinlenecek klip
modelFile = 'v2_gru512_sa.mat';    % <-- kullanilacak model
dataRoot  = 'dataset_v2';

L = load(modelFile);
maskPower = 1;
if isfield(L, 'maskPower'), maskPower = L.maskPower; end

noisyFile = fullfile(dataRoot, 'test', 'noisy', clipName);
cleanFile = fullfile(dataRoot, 'test', 'clean', clipName);

% Modelin maskesini hesapla ve uygula
[F, ~, X] = nsFeatures(noisyFile);
Mh = predict(L.net, dlarray(single((F - L.mu) ./ L.sigma), "TC"));
Mh = double(gather(extractdata(Mh))) .^ maskPower;
if size(Mh, 1) ~= size(X, 1), Mh = Mh.'; end

x = audioread(noisyFile);          % gurultulu
y = nsISTFT(Mh .* X);              % modelin ciktisi
s = audioread(cleanFile);          % temiz

% Klibin SNR seviyesini kayitlardan bul
T = readtable(fullfile(dataRoot, 'test', 'metadata.csv'), 'TextType', 'string', 'Delimiter', ',');
fprintf('%s (giris SNR: %d dB)\n', clipName, T.snr_dB(T.file == clipName));

fs = 16000;
fprintf('  1) Gurultulu...\n');       sound(x, fs);  pause(numel(x)/fs + 0.5);
fprintf('  2) Modelin ciktisi...\n'); sound(y, fs);  pause(numel(y)/fs + 0.5);
fprintf('  3) Temiz...\n');           sound(s, fs);  pause(numel(s)/fs + 0.5);

% Tekrar dinlemek icin:  sound(y, fs)
