%% step8_listening_clips.m
% Dinleme testinde kullanilacak 9 klibin (8 test + 1 alistirma) model
% ciktisini uretir ve dinleme_testi klasorune yazar. Birkac saniye surer.
%
% Klipler elle secilmedi: gurultu kaydi egitimde gecmeyen 412 test klibinden,
% sabit bir rastgelelikle secildi (-5, 0, 5, 10 dB'den ikiser tane).

klipler = {'test_00367.wav', 'test_00584.wav', 'test_00381.wav', 'test_01096.wav', ...
           'test_00979.wav', 'test_00440.wav', 'test_00921.wav', 'test_01162.wav', ...
           'test_01029.wav'};
model = load('v2_crn512_sa_full.mat');
cikis = 'dinleme_testi';
if ~isfolder(cikis), mkdir(cikis); end

for i = 1:numel(klipler)
    [F, ~, X] = nsFeatures(fullfile('dataset_v2', 'test', 'noisy', klipler{i}));
    y = nsISTFT(nsPredictMask(model, F) .* X);
    audiowrite(fullfile(cikis, ['model_' klipler{i}]), single(y), 16000, 'BitsPerSample', 32);
    fprintf('%d / %d\n', i, numel(klipler));
end
