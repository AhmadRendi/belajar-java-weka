package ahmad.rendi.belajar.weka.belajarjavaweka.dto.response;

import ahmad.rendi.belajar.weka.belajarjavaweka.dto.request.LoanRequest;
import org.springframework.stereotype.Service;
import weka.classifiers.lazy.IBk;
import weka.core.Attribute;
import weka.core.DenseInstance;
import weka.core.Instances;
import weka.core.converters.ArffLoader;

import java.io.IOError;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

@Service
public class WekaKnnService {

    private IBk ibk;

    private Instances loadDataset(){
        try(InputStream io = getClass().getResourceAsStream("/data/dataset.arff")){
            assert io != null;
            return new Instances(new InputStreamReader(io));
        }catch (IOException e){
            throw new RuntimeException(e);
        }
    }

    private List<Attribute> createAttributeList(){
        List<Attribute> attributeList = new ArrayList<>();

        attributeList.add(new Attribute("umur"));
        attributeList.add(new Attribute("gaji"));
        attributeList.add(new Attribute("lama_kerja"));

        ArrayList<String> classValues = new ArrayList<>();
        classValues.add("layak");
        classValues.add("tidak_layak");
        attributeList.add(new Attribute("status", classValues));

        return attributeList;
    }

    private DenseInstance createInstance(int size, List<Attribute> attributeList, LoanRequest request){
        DenseInstance instance = new DenseInstance(size);
        instance.setValue(attributeList.get(0), request.getUmur());
        instance.setValue(attributeList.get(1), request.getGaji());
        instance.setValue(attributeList.get(2), request.getLamaKerja());

        return instance;
    }

    public String predict(LoanRequest request) throws Exception {
        Instances dataset = loadDataset();

        dataset.setClassIndex(dataset.numAttributes() - 1);

//        KNN (k = 3)
        IBk ibk = new IBk(3);

        ibk.buildClassifier(dataset);

        List<Attribute> attributeList = createAttributeList();

        Instances testData = new Instances("TestInstances", (ArrayList<Attribute>) attributeList, 1);
        testData.setClassIndex(testData.numAttributes() - 1);

        DenseInstance instance = createInstance(attributeList.size(), attributeList, request);
        instance.setDataset(testData);

        testData.add(instance);

        double result = ibk.classifyInstance(testData.firstInstance());

        return testData.classAttribute().value((int) result);

    }

}
