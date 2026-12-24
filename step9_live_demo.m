%% step9_live_demo.m
% Canli gurultu bastirma: mikrofondan gelen sesi 16 ms'lik parcalar halinde
% isler ve kulakliga verir.
%
%   Bosluk tusu / dugme : modeli ac-kapat (kapaliyken islenmemis ses duyulur)
%   Durdur / Esc        : bitir; girdi ve model ciktisi kayitlar klasorune yazilir
%
% Kulaklik kullanilmalidir; hoparlorde ses mikrofona geri doner ve oter.
% Gerekli dosyalar: nsFastNet.m, nsFastStep.m, nsToFreqImage.m, model dosyasi

modelFile = 'v2_crn512_sa_full.mat';
micName   = '';                        % bos: Windows'un varsayilan aygiti
outName   = '';                        % aygit adlari: getAudioDevices(audioDeviceReader)
maxDakika = 5;

fs = 16000;  nfft = 512;  hop = 256;
w    = hann(nfft, 'periodic');
wSum = w(1:hop).^2 + w(hop+1:end).^2;

%% Model
mdl = load(modelFile);
mdl.net = dlupdate(@gather, mdl.net);
P  = nsFastNet(mdl);
mu = single(mdl.mu(:));  sigma = single(mdl.sigma(:));
maskPower = mdl.maskPower;

%% Ses aygitlari
mic = audioDeviceReader('SampleRate', fs, 'SamplesPerFrame', hop);
if ~isempty(micName), mic.Device = micName; end
spk = audioDeviceWriter('SampleRate', fs);
if ~isempty(outName), spk.Device = outName; end

%% Pencere
nGoster = 250;                         % ekranda gorunen dilim sayisi (4 sn)
resX = -100 * ones(257, nGoster);  resY = resX;
fig = figure('Name', 'Canli gurultu bastirma', 'NumberTitle', 'off', 'Color', 'w');
setappdata(fig, 'acik', true);  setappdata(fig, 'dur', false);
zaman = (-nGoster+1:0) * hop / fs;  frek = (0:256) * fs / nfft / 1000;
subplot(2,1,1);  im1 = imagesc(zaman, frek, resX, [-60 20]);  axis xy;
title('Mikrofon');  ylabel('kHz');
subplot(2,1,2);  im2 = imagesc(zaman, frek, resY, [-60 20]);  axis xy;
title('Modelin ciktisi');  ylabel('kHz');  xlabel('Zaman (s)');
dugme = uicontrol(fig, 'Style', 'pushbutton', 'Units', 'normalized', ...
    'Position', [0.02 0.01 0.22 0.06], 'String', 'Model ACIK', 'FontWeight', 'bold');
dugme.Callback = @(~,~) degistir(fig, dugme);
uicontrol(fig, 'Style', 'pushbutton', 'Units', 'normalized', ...
    'Position', [0.80 0.01 0.18 0.06], 'String', 'Durdur', ...
    'Callback', @(~,~) setappdata(fig, 'dur', true));
fig.WindowKeyPressFcn = @(~,e) tus(e, fig, dugme);

%% Dongu
nMax  = round(maxDakika * 60 * fs / hop);
girdi = zeros(nMax*hop, 1, 'single');  cikti = girdi;
sure  = zeros(nMax, 1);  kayip = 0;
h1 = zeros(P.nH, 1, 'single');  h2 = h1;
buf = zeros(nfft, 1);  tail = zeros(hop, 1);
t = 0;
while t < nMax && ishandle(fig) && ~getappdata(fig, 'dur')
    [yeni, tasan] = mic();
    t  = t + 1;
    t0 = tic;
    yeni = double(mean(yeni, 2));
    ham  = buf(hop+1:end);             % ciktiyla ayni ana denk gelen islenmemis ses
    buf  = [ham; yeni];

    X = fft(w .* buf);
    X = X(1:nfft/2+1);
    [M, h1, h2] = nsFastStep(P, (single(log10(abs(X) + 1e-6)) - mu) ./ sigma, h1, h2);
    Y   = (double(M) .^ maskPower) .* X;
    seg = w .* real(ifft([Y; conj(Y(end-1:-1:2))]));
    y   = (tail + seg(1:hop)) ./ wSum;
    tail = seg(hop+1:end);

    k = (t-1)*hop + (1:hop);
    girdi(k) = ham;  cikti(k) = y;
    resX = [resX(:, 2:end), 20*log10(abs(X) + 1e-6)];
    resY = [resY(:, 2:end), 20*log10(abs(Y) + 1e-6)];
    sure(t) = toc(t0);

    if getappdata(fig, 'acik'), ses = y; else, ses = ham; end
    eksik = spk(max(min(ses, 1), -1));
    if t > 60, kayip = kayip + double(tasan) + double(eksik); end

    if mod(t, 8) == 0
        im1.CData = resX;  im2.CData = resY;
        drawnow limitrate
    end
end
release(mic);  release(spk);

%% Kaydet
girdi = girdi(1:t*hop);  cikti = cikti(1:t*hop);
if ~isfolder('kayitlar'), mkdir('kayitlar'); end
ad = fullfile('kayitlar', ['canli_' datestr(now, 'yyyymmdd_HHMMSS')]);
audiowrite([ad '_girdi.wav'], girdi, fs, 'BitsPerSample', 32);
audiowrite([ad '_cikti.wav'], cikti, fs, 'BitsPerSample', 32);
fprintf('Sure: %.1f s | parca basina hesap: ortalama %.2f ms, en uzun %.2f ms (butce 16 ms)\n', ...
    t*hop/fs, 1000*mean(sure(1:t)), 1000*max(sure(1:t)));
fprintf('Kayip ses: %.1f ms\n', 1000*kayip/fs);
fprintf('Kayitlar: %s_girdi.wav, %s_cikti.wav\n', ad, ad);

%% Yardimci fonksiyonlar
function degistir(fig, dugme)
    acik = ~getappdata(fig, 'acik');
    setappdata(fig, 'acik', acik);
    if acik, dugme.String = 'Model ACIK'; else, dugme.String = 'Model KAPALI'; end
end

function tus(e, fig, dugme)
    switch e.Key
        case 'space',  degistir(fig, dugme);
        case 'escape', setappdata(fig, 'dur', true);
    end
end
