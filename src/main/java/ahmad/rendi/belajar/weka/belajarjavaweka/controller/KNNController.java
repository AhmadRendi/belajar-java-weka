package ahmad.rendi.belajar.weka.belajarjavaweka.controller;

import ahmad.rendi.belajar.weka.belajarjavaweka.dto.request.LoanRequest;
import ahmad.rendi.belajar.weka.belajarjavaweka.dto.response.WekaKnnService;
import lombok.AllArgsConstructor;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping
@AllArgsConstructor
public class KNNController {

    private WekaKnnService wekaKnnService;

    @PostMapping("/predict")
    public ResponseEntity<String> predict(@RequestBody LoanRequest loanRequest) throws Exception {
        String predict = wekaKnnService.predict(loanRequest);
        return ResponseEntity.ok(predict);
    }
}
