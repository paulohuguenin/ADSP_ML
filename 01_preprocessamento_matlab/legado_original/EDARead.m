
%for kSignal = [2 5:13 17:20]
% for kSignal = [18]
for kSignal = [1]
    disp(['Lendo arquivo ' num2str(kSignal)]);
    [origSignal,Fs,tm]= rdsamp(['Subject' num2str(kSignal) '_AccTempEDA.hea']);
    %Fs = 8;
%     origSignal = origSignal(4000:14000,:)
%     tm = tm(4000:14000)
    signal = origSignal(:,5);
%     signal = movmean(origSignal(:,5),8);
%     h = firls(50,[0 1/8 1/2 1],[1 1 0 0]);
    h = fir1(100,0.125,'low');
    signal = filtfilt(h,1,signal);
%     signal = decimate(signal,8);
%     plot(signal)
%     pause
    % normSig = norm(signal);
    % signal = signal/normSig;
    for blockSize = [64,128,256,512,1024]:
        
%     if (kSignal==7 || kSignal==17)
%         blockSize = 128;
%     elseif (kSignal==2 || kSignal==9 || kSignal==10 || kSignal==12 || kSignal==13)
%         blockSize = 256;
%     else
%         blockSize = 512;
%     end
    
    nBlock = ceil(length(signal)/blockSize);
    % signal = [signal; zeros(nBlock*blockSize-length(signal),1)];
    % nBlock = 1;
%     r = zeros(blockSize,1);
    chosenR = zeros(blockSize,1);
    ap = zeros(length(signal),1);
    normBlock = zeros(nBlock,1);
    % discBeta = 10^(-3)*(-1:0.001:1);
    fl = 0;
    % alpha=-10:0.001:10;
    % beta=-10:0.001:10;
    disp('Calculando mínimos quadrados');
    
    for kBlock = 1:nBlock
        disp(['Bloco: ' num2str(kBlock)]);
        ini = blockSize*(kBlock-1)+1;
        fim = blockSize*kBlock;

        if kBlock == ceil(length(signal)/blockSize)
            v = signal(ini:end);
            t = tm(ini:end);
        else
            v = signal(ini:fim);
            t = tm(ini:fim);
        end
        
        r = zeros(length(v),1);
        
        if (kBlock == 1)
%             X = [ones(length(t),1) (length(t-1)*t/max(t))];
            [r beta] = OLS(Fs.*t-min(Fs.*t),v,0);
            alpha = r(end);
%             figure
%             plot(r)
%             hold on
%             plot(v)
%             hold off
%             pause
              disp(beta)
              
        elseif (kBlock == ceil(length(signal)/blockSize))
            [r beta] = OLS(Fs.*t-min(Fs.*t),v-alpha,1);
%             r = OLS(Fs.*t,v);
%             figure
%             plot(r)
%             hold on
%             plot(r+alpha)
%             plot(v)
%             hold off
            r = r+alpha;
            alpha = r(end);
%             pause
        else
            [r beta] = OLS(Fs.*t-min(Fs.*t),v-alpha,1);
%             figure
%             plot(r);
%             hold on
%             plot(r+alpha);
%             plot(v)
%             hold off
            r = r+alpha;
            alpha = r(end);
%             pause
%             r = OLS(Fs.*t,v);
%             figure
%             hold on
%             plot(t,r)
%             plot(t,v)
%             hold off
%             pause
        end
        
%         chosenAlpha(kBlock) = alphaList(vr2==min(vr2));
%         chosenBeta(kBlock) = betaList(vr2==min(vr2));

%         for i = 1:blockSize
%             chosenR(i,kBlock) = chosenAlpha(kBlock) + chosenBeta(kBlock)*i;
%         end

%         for i = 1:blockSize
%             chosenR(i,kBlock) = r';
%         end

        if kBlock == ceil(length(signal)/blockSize)
            ap(ini:end) = v-r';
        else
            ap(ini:fim) = v-r';
        end
    end
%     
%     disp('Gerando gráficos');
% %     ap = ap + abs(min(ap));
%     figure;
%     subplot(2,1,1);
%     hold on;
%     plot(signal,'r');
%     plot(signal-ap,'g');
% %     ap = ap + abs(min(ap));
% %     t = ap(ap<0);
% %     abs(mean(t))
% %     ap = ap + abs(mean(t));
%     plot(ap,'b');
%     hold off;
% %     figure;
%     subplot(2,1,2);
%     plot(ap,'b');
%     hold on;
%     %plot(origSignal(:,5),'r--');
%      %plot(signal-ap,'--');
%     hold off;
%     drawnow;
%     
%     
%     decap = ap./max(abs(min(ap)),abs(max(ap)));
%     decap = decimate(ap,8)./max(abs(min(decimate(ap,8))),abs(max(decimate(ap,8))));
    
    %audiowrite(['edaMMQ' num2str(kSignal) '.wav'],decap,8);
    erroMmq = signal-((signal-ap));
    snrCvx = snr(signal,e);
    snrMmq = snr(signal,erroMmq);
    end
end