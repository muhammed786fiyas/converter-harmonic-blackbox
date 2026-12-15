model = 'harmonic_rectifier';
loads = [36.75 100 200 367.5 500 720];   % ohms

figure;
for k = 1:length(loads)
    set_param([model '/RL'], 'Resistance', num2str(loads(k)));
    simOut = sim(model, 'StopTime', '0.4');   % was 0.1 — now 1.0s
    subplot(2,3,k);
    plot(simOut.i_r.Time, simOut.i_r.Data);
    title(sprintf('R_L = %.2f \\Omega', loads(k)));
    xlabel('t (s)'); ylabel('i_r (A)');
end