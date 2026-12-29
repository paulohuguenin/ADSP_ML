%% Comparação entre MMQ (Mínimos Quadrados) e cvxEDA (Capítulo 1 — Tabela 1, Fig. 9 e 10)
% Avalia a estimativa da componente tônica via MMQ para blocos de 64, 128,
% 256, 512 e 1024 amostras e compara graficamente com o algoritmo cvxEDA.
%
% Como executar (no MATLAB):
%   1. Extraia os sinais brutos da PhysioNet em `../dados/physionet_bruto/`.
%   2. Execute: `run('01_preprocessamento_matlab/comparar_mmq_cvxeda.m')`.

clear; clc;

scriptDir  = fileparts(mfilename('fullpath'));
rawDataDir = fullfile(scriptDir, '..', 'dados', 'physionet_bruto');

if ~exist(rawDataDir, 'dir')
    error('Pasta de dados brutos PhysioNet não encontrada: %s', rawDataDir);
end

addpath(scriptDir);
addpath(rawDataDir);

h          = fir1(100, 0.125, 'low');
blockSizes = [64, 128, 256, 512, 1024];
sinais     = 1:20;

snrMmq = NaN(length(sinais), length(blockSizes));
snrCvx = NaN(length(sinais), 1);

for idxSig = 1:length(sinais)
    kSignal = sinais(idxSig);
    heaFile = fullfile(rawDataDir, sprintf('Subject%d_AccTempEDA.hea', kSignal));
    if ~exist(heaFile, 'file')
        continue;
    end

    [origSignal, Fs, tm] = rdsamp(heaFile);
    signalOrig = origSignal(:, 5);
    signal     = filtfilt(h, 1, signalOrig);

    [fasica, ~, tonica, ~, ~, ~, ~] = cvxEDA(signal, 1/Fs);
    snrCvx(idxSig) = snr(signal, signal - tonica);

    for ibS = 1:length(blockSizes)
        blockSize = blockSizes(ibS);
        nBlock    = ceil(length(signal) / blockSize);
        ap        = zeros(length(signal), 1);

        for kBlock = 1:nBlock
            ini = blockSize * (kBlock - 1) + 1;
            fim = min(blockSize * kBlock, length(signal));
            v   = signal(ini:fim);
            t   = tm(ini:fim);

            if kBlock == 1
                [r, ~] = OLS(Fs .* t - min(Fs .* t), v, 0);
                alpha  = r(end);
            else
                [r, ~] = OLS(Fs .* t - min(Fs .* t), v - alpha, 1);
                r      = r + alpha;
                alpha  = r(end);
            end
            ap(ini:fim) = v - r';
        end

        snrMmq(idxSig, ibS) = snr(signal, ap);

        % Exemplo gráfico para o sinal 9 com bloco de 128 amostras (Figura 10)
        if kSignal == 9 && blockSize == 128
            figure('Name', 'Comparacao MMQ vs cvxEDA');
            subplot(3, 1, 1);
            plot(tm, signal, 'k');
            title('Sinal Original'); ylabel('Amplitude');

            subplot(3, 1, 2);
            plot(tm, signal - ap, 'b'); hold on;
            plot(tm, tonica, 'r'); hold off;
            title('Componente Tônica'); ylabel('Amplitude');
            legend('MMQ', 'cvxEDA');

            subplot(3, 1, 3);
            plot(tm, fasica, 'r'); hold on;
            plot(tm, ap, 'b'); hold off;
            title('Componente Fásica'); xlabel('Tempo (s)'); ylabel('Amplitude');
            legend('cvxEDA', 'MMQ');
        end
    end
end

fprintf('\n=== Tabela 1: SNR médio (dB) da estimativa tônica via MMQ ===\n');
for ibS = 1:length(blockSizes)
    vals = snrMmq(:, ibS);
    vals = vals(~isnan(vals));
    fprintf('Bloco %4d amostras: %.2f +/- %.2f dB\n', blockSizes(ibS), mean(vals), std(vals));
end
